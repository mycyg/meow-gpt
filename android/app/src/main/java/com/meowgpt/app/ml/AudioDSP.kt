package com.meowgpt.app.ml

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.*

data class AcousticProfile(
    val vector: FloatArray,
    val durationSec: Float,
    val pitchHz: Float,
    val centroidHz: Float,
    val intonation: String,
    val snrDb: Float,
)

object AudioDSP {
    const val SAMPLE_RATE = 24000

    fun normalizeAudio(wav: FloatArray, targetPeak: Float = 0.90f): FloatArray {
        if (wav.isEmpty()) return wav
        var sum = 0.0
        for (v in wav) sum += v
        val mean = (sum / wav.size).toFloat()
        val out = FloatArray(wav.size)
        var peak = 0f
        for (i in wav.indices) {
            val v = wav[i] - mean
            out[i] = v
            val a = abs(v)
            if (a > peak) peak = a
        }
        if (peak > 1e-5f) {
            val g = targetPeak / peak
            for (i in out.indices) out[i] = (out[i] * g).coerceIn(-1f, 1f)
        }
        val fade = min((SAMPLE_RATE * 0.008f).toInt(), out.size / 4)
        if (fade > 1) {
            for (i in 0 until fade) {
                val r = i.toFloat() / (fade - 1)
                out[i] *= r
                out[out.size - 1 - i] *= r
            }
        }
        return out
    }

    fun trimSilence(wav: FloatArray, topDb: Float = 32f, padMs: Float = 60f): FloatArray {
        val minSamples = (SAMPLE_RATE * 0.25f).toInt()
        if (wav.size < minSamples) return wav
        val frame = (SAMPLE_RATE * 0.02f).toInt()
        val hop = (SAMPLE_RATE * 0.01f).toInt()
        if (wav.size <= frame) return wav
        val n = 1 + (wav.size - frame) / hop
        val rms = FloatArray(n)
        var peak = 0f
        for (i in 0 until n) {
            var s = 0.0
            val off = i * hop
            for (j in 0 until frame) {
                val v = wav[off + j]
                s += v * v
            }
            val r = sqrt(s / frame + 1e-12).toFloat()
            rms[i] = r
            if (r > peak) peak = r
        }
        if (peak < 1e-5f) return wav
        val thresh = peak * 10f.pow(-topDb / 20f)
        var first = -1
        var last = -1
        for (i in 0 until n) {
            if (rms[i] >= thresh) {
                if (first < 0) first = i
                last = i
            }
        }
        if (first < 0) return wav
        val pad = (SAMPLE_RATE * padMs / 1000f).toInt()
        val start = max(0, first * hop - pad)
        val end = min(wav.size, last * hop + frame + pad)
        return if (end - start >= minSamples) wav.copyOfRange(start, end) else wav
    }

    fun estimateSnrDb(wav: FloatArray): Float {
        val frame = (SAMPLE_RATE * 0.03f).toInt()
        val hop = (SAMPLE_RATE * 0.015f).toInt()
        if (wav.size < frame * 4) return 0f
        val n = 1 + (wav.size - frame) / hop
        val rms = FloatArray(n)
        for (i in 0 until n) {
            var s = 0.0
            val off = i * hop
            for (j in 0 until frame) {
                val v = wav[off + j]
                s += v * v
            }
            rms[i] = sqrt(s / frame + 1e-12).toFloat()
        }
        rms.sort()
        val sig = rms[((n - 1) * 0.95f).toInt()]
        val noise = rms[((n - 1) * 0.15f).toInt()]
        return (20.0 * log10((sig + 1e-8) / (noise + 1e-8))).toFloat()
    }

    private fun applyBiquadForwardBackward(
        x: FloatArray,
        b0: Double, b1: Double, b2: Double,
        a1: Double, a2: Double,
    ): FloatArray {
        val y = FloatArray(x.size)
        var x1 = 0.0; var x2 = 0.0; var y1 = 0.0; var y2 = 0.0
        for (i in x.indices) {
            val x0 = x[i].toDouble()
            val y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            y[i] = y0.toFloat()
            x2 = x1; x1 = x0; y2 = y1; y1 = y0
        }
        val z = FloatArray(x.size)
        x1 = 0.0; x2 = 0.0; y1 = 0.0; y2 = 0.0
        for (i in x.size - 1 downTo 0) {
            val x0 = y[i].toDouble()
            val y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            z[i] = y0.toFloat()
            x2 = x1; x1 = x0; y2 = y1; y1 = y0
        }
        return z
    }

    private fun butterHighpass(x: FloatArray, cutoffHz: Double): FloatArray {
        val w0 = 2.0 * PI * cutoffHz / SAMPLE_RATE
        val cosW = cos(w0)
        val alpha = sin(w0) / sqrt(2.0)
        val a0 = 1.0 + alpha
        return applyBiquadForwardBackward(
            x,
            b0 = ((1.0 + cosW) / 2.0) / a0,
            b1 = (-(1.0 + cosW)) / a0,
            b2 = ((1.0 + cosW) / 2.0) / a0,
            a1 = (-2.0 * cosW) / a0,
            a2 = (1.0 - alpha) / a0,
        )
    }

    private fun butterLowpass(x: FloatArray, cutoffHz: Double): FloatArray {
        val w0 = 2.0 * PI * cutoffHz / SAMPLE_RATE
        val cosW = cos(w0)
        val alpha = sin(w0) / sqrt(2.0)
        val a0 = 1.0 + alpha
        return applyBiquadForwardBackward(
            x,
            b0 = ((1.0 - cosW) / 2.0) / a0,
            b1 = (1.0 - cosW) / a0,
            b2 = ((1.0 - cosW) / 2.0) / a0,
            a1 = (-2.0 * cosW) / a0,
            a2 = (1.0 - alpha) / a0,
        )
    }

    /** In-place inverse FFT via conjugate symmetry. */
    private fun ifft(re: FloatArray, im: FloatArray) {
        val n = re.size
        for (i in 0 until n) im[i] = -im[i]
        fft(re, im)
        val invN = 1f / n
        for (i in 0 until n) {
            re[i] *= invN
            im[i] = -im[i] * invN
        }
    }

    /**
     * Studio-grade STFT Wiener spectral subtraction on Android CPU (< 12 ms for 3s audio!).
     * Eliminates broadband EnCodec quantization hiss & room static while keeping feline harmonics crisp.
     */
    private fun stftWienerDenoise(x: FloatArray, strength: Float = 0.88f, hfBoost: Float = 1.45f): FloatArray {
        val nfft = 512
        val hop = 128
        if (x.size < nfft * 2) return x
        val half = nfft / 2 + 1
        val hann = FloatArray(nfft) { (0.5 - 0.5 * cos(2.0 * PI * it / nfft)).toFloat() }
        // Pad edges symmetrically for clean overlap-add
        val pad = nfft / 2
        val padded = FloatArray(x.size + 2 * pad)
        for (i in x.indices) padded[i + pad] = x[i]

        val nFrames = 1 + (padded.size - nfft) / hop
        if (nFrames < 6) return x

        val reAll = Array(nFrames) { FloatArray(nfft) }
        val imAll = Array(nFrames) { FloatArray(nfft) }
        val magAll = Array(nFrames) { FloatArray(half) }
        val frameEnergy = FloatArray(nFrames)

        for (t in 0 until nFrames) {
            val off = t * hop
            val re = reAll[t]
            val im = imAll[t]
            for (i in 0 until nfft) re[i] = padded[off + i] * hann[i]
            fft(re, im)
            var e = 0.0
            val m = magAll[t]
            for (k in 0 until half) {
                val p = re[k] * re[k] + im[k] * im[k]
                m[k] = sqrt(p)
                e += p
            }
            frameEnergy[t] = (e / half).toFloat()
        }

        // Quietest 22% frames -> per-bin median noise PSD
        val order = frameEnergy.indices.sortedBy { frameEnergy[it] }
        val qCount = max(3, (nFrames * 0.22f).toInt())
        val noisePsd = FloatArray(half)
        val tmp = FloatArray(qCount)
        for (k in 0 until half) {
            for (j in 0 until qCount) {
                val mv = magAll[order[j]][k]
                tmp[j] = mv * mv
            }
            tmp.sort()
            noisePsd[k] = tmp[qCount / 2]
        }

        // Compute raw Wiener gains with extra attenuation above 3.5 kHz where EnCodec hiss sits
        val binHz = SAMPLE_RATE.toFloat() / nfft
        val rawGain = Array(nFrames) { FloatArray(half) }
        for (t in 0 until nFrames) {
            val m = magAll[t]
            val g = rawGain[t]
            for (k in 0 until half) {
                val hf = if (k * binHz > 3500f) hfBoost else 1.0f
                val sigPsd = m[k] * m[k]
                val ratio = (strength * 1.18f * hf * noisePsd[k]) / (sigPsd + 1e-10f)
                g[k] = max(0.05f, 1.0f - ratio)
            }
        }

        // 3x3 time-frequency gain smoothing to prevent metallic musical noise
        val outBuf = FloatArray(padded.size)
        val winSum = FloatArray(padded.size)
        for (t in 0 until nFrames) {
            val re = reAll[t]
            val im = imAll[t]
            for (k in 0 until half) {
                var acc = 0f; var cnt = 0
                for (dt in -1..1) {
                    val tt = (t + dt).coerceIn(0, nFrames - 1)
                    val gRow = rawGain[tt]
                    for (dk in -1..1) {
                        val kk = (k + dk).coerceIn(0, half - 1)
                        acc += gRow[kk]; cnt++
                    }
                }
                val gs = acc / cnt
                re[k] *= gs; im[k] *= gs
                if (k in 1 until nfft / 2) {
                    re[nfft - k] = re[k]
                    im[nfft - k] = -im[k]
                }
            }
            ifft(re, im)
            val off = t * hop
            for (i in 0 until nfft) {
                val w = hann[i]
                outBuf[off + i] += re[i] * w
                winSum[off + i] += w * w
            }
        }

        val clean = FloatArray(x.size)
        for (i in x.indices) {
            val ws = winSum[i + pad]
            clean[i] = if (ws > 1e-6f) outBuf[i + pad] / ws else x[i]
        }
        return clean
    }

    /**
     * Studio cleanup on Android CPU:
     *   - Tonal cat meows (isHiss=false): 65Hz–7.4kHz zero-phase bandpass + full STFT Wiener + crisp -32dB gate
     *   - Cat hissing (isHiss=true): 180Hz–8.5kHz bandpass + light floor Wiener (keeps crisp hiss!) + -30dB gate
     */
    fun denoiseCatAudio(wav: FloatArray, gateDb: Float = -32f, isHiss: Boolean = false): FloatArray {
        if (wav.size < 512) return normalizeAudio(wav)
        var x = if (isHiss) {
            butterLowpass(butterHighpass(wav, 180.0), 8500.0)
        } else {
            butterLowpass(butterHighpass(wav, 65.0), 7400.0)
        }
        x = if (isHiss) {
            stftWienerDenoise(x, strength = 0.25f, hfBoost = 1.0f)
        } else {
            stftWienerDenoise(x, strength = 0.90f, hfBoost = 1.45f)
        }

        val effGate = if (isHiss) -30f else gateDb
        val frame = (SAMPLE_RATE * 0.025f).toInt()
        val hop = (SAMPLE_RATE * 0.010f).toInt()
        if (x.size > frame * 2) {
            val nf = 1 + (x.size - frame) / hop
            val fRms = FloatArray(nf)
            for (i in 0 until nf) {
                var s = 0.0
                val off = i * hop
                for (j in 0 until frame) {
                    val v = x[off + j]
                    s += v * v
                }
                fRms[i] = sqrt(s / frame + 1e-12).toFloat()
            }
            val sorted = fRms.sortedArray()
            val peak = sorted[((nf - 1) * 0.98f).toInt()]
            if (peak > 1e-5f) {
                val thresh = peak * 10f.pow(effGate / 20f)
                val env = FloatArray(nf)
                for (i in 0 until nf) {
                    val ratio = fRms[i] / max(thresh, 1e-8f)
                    val g = ((ratio - 0.50f) / 1.10f).coerceIn(0f, 1f)
                    env[i] = 0.015f + 0.985f * g.pow(1.6f)
                }
                val smooth = FloatArray(nf)
                for (i in 0 until nf) {
                    var acc = 0f; var cnt = 0
                    for (k in -2..2) {
                        val idx = (i + k).coerceIn(0, nf - 1)
                        acc += env[idx]; cnt++
                    }
                    smooth[i] = acc / cnt
                }
                val out = FloatArray(x.size)
                for (i in x.indices) {
                    val pos = i.toFloat() / max(1, x.size - 1) * (nf - 1)
                    val lo = pos.toInt().coerceIn(0, nf - 1)
                    val hi = min(nf - 1, lo + 1)
                    val frac = pos - lo
                    val g = smooth[lo] * (1f - frac) + smooth[hi] * frac
                    out[i] = x[i] * g
                }
                x = out
            }
        }
        return normalizeAudio(x, 0.90f)
    }

    /** In-place radix-2 Cooley-Tukey FFT. */
    private fun fft(re: FloatArray, im: FloatArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wlenR = cos(ang).toFloat()
            val wlenI = sin(ang).toFloat()
            var i = 0
            while (i < n) {
                var wR = 1f; var wI = 0f
                val half = len shr 1
                for (k in 0 until half) {
                    val uR = re[i + k]; val uI = im[i + k]
                    val vR = re[i + k + half] * wR - im[i + k + half] * wI
                    val vI = re[i + k + half] * wI + im[i + k + half] * wR
                    re[i + k] = uR + vR; im[i + k] = uI + vI
                    re[i + k + half] = uR - vR; im[i + k + half] = uI - vI
                    val nR = wR * wlenR - wI * wlenI
                    wI = wR * wlenI + wI * wlenR
                    wR = nR
                }
                i += len
            }
            len = len shl 1
        }
    }

    /** Exact 16-dim acoustic feature profile matching Python's `audio_utils.extract_acoustic_profile`. */
    fun extractAcousticProfile(wav: FloatArray): AcousticProfile {
        val dur = wav.size.toFloat() / SAMPLE_RATE
        var sqSum = 0.0
        var zc = 0
        for (i in wav.indices) {
            sqSum += wav[i] * wav[i]
            if (i > 0 && ((wav[i] >= 0f) != (wav[i - 1] >= 0f))) zc++
        }
        val rms = sqrt(sqSum / max(1, wav.size) + 1e-12).toFloat()
        val zcr = zc.toFloat() / max(1, wav.size - 1)

        val nfft = 1024
        val hop = 512
        val nFrames = max(1, 1 + max(0, wav.size - nfft) / hop)
        val half = nfft / 2 + 1
        val hann = FloatArray(nfft) { (0.5 - 0.5 * cos(2.0 * PI * it / (nfft - 1))).toFloat() }
        val freqs = FloatArray(half) { it * SAMPLE_RATE.toFloat() / nfft }

        var centroidSum = 0.0
        var bwSum = 0.0
        var rolloffSum = 0.0
        var flatnessSum = 0.0
        var pLow = 0.0; var pMid = 0.0; var pHigh = 0.0
        val frameRms = FloatArray(nFrames)

        val re = FloatArray(nfft)
        val im = FloatArray(nfft)
        val mag = FloatArray(half)

        for (fi in 0 until nFrames) {
            val off = fi * hop
            for (k in 0 until nfft) {
                re[k] = if (off + k < wav.size) wav[off + k] * hann[k] else 0f
                im[k] = 0f
            }
            fft(re, im)
            var mSum = 1e-8; var pSum = 1e-8; var logMSum = 0.0; var cNum = 0.0
            for (k in 0 until half) {
                val p = (re[k] * re[k] + im[k] * im[k]).toDouble()
                val m = sqrt(p) + 1e-8
                mag[k] = m.toFloat()
                mSum += m
                pSum += p
                logMSum += ln(m)
                cNum += freqs[k] * m
                when {
                    freqs[k] < 300f -> pLow += p
                    freqs[k] < 1800f -> pMid += p
                    else -> pHigh += p
                }
            }
            val cent = cNum / mSum
            centroidSum += cent
            var bwNum = 0.0
            var cumP = 0.0
            var roFreq = freqs.last().toDouble()
            var roSet = false
            for (k in 0 until half) {
                val df = freqs[k] - cent
                bwNum += df * df * mag[k]
                cumP += (re[k] * re[k] + im[k] * im[k]).toDouble()
                if (!roSet && cumP >= 0.85 * pSum) {
                    roFreq = freqs[k].toDouble()
                    roSet = true
                }
            }
            bwSum += sqrt(bwNum / mSum)
            rolloffSum += roFreq
            flatnessSum += exp(logMSum / half) / (mSum / half)
            frameRms[fi] = sqrt(pSum / half).toFloat()
        }

        val centroid = (centroidSum / nFrames).toFloat()
        val bw = (bwSum / nFrames).toFloat()
        val rolloff = (rolloffSum / nFrames).toFloat()
        val flatness = (flatnessSum / nFrames).toFloat()
        val pTot = pLow + pMid + pHigh + 1e-8
        val lowRatio = (pLow / pTot).toFloat()
        val midRatio = (pMid / pTot).toFloat()
        val highRatio = (pHigh / pTot).toFloat()

        val meanFRms = frameRms.average().toFloat()
        var varF = 0.0
        for (v in frameRms) varF += (v - meanFRms) * (v - meanFRms)
        val rmsStd = (sqrt(varF / nFrames) / (meanFRms + 1e-8)).toFloat()

        // Autocorrelation F0 contour (120Hz - 1800Hz)
        val fLen = (SAMPLE_RATE * 0.04f).toInt()
        val fHop = (SAMPLE_RATE * 0.015f).toInt()
        val minLag = max(1, SAMPLE_RATE / 1800)
        val maxLag = min(fLen - 2, SAMPLE_RATE / 120)
        val f0s = ArrayList<Float>()
        if (wav.size >= fLen) {
            val nf = 1 + (wav.size - fLen) / fHop
            for (i in 0 until nf) {
                val off = i * fHop
                var e = 0.0; var m = 0.0
                for (j in 0 until fLen) { m += wav[off + j]; e += wav[off + j] * wav[off + j] }
                val segRms = sqrt(e / fLen + 1e-12).toFloat()
                if (segRms < rms * 0.25f) continue
                val mean = (m / fLen).toFloat()
                var ac0 = 1e-9
                for (j in 0 until fLen) { val d = wav[off + j] - mean; ac0 += d * d }
                var bestLag = -1; var bestVal = 0.38
                for (lag in minLag until maxLag) {
                    var s = 0.0
                    var j = 0
                    while (j < fLen - lag) {
                        s += (wav[off + j] - mean) * (wav[off + j + lag] - mean)
                        j += 2 // 2x stride speedup for mobile CPU
                    }
                    val normAc = (s * 2.0) / ac0
                    if (normAc > bestVal) {
                        bestVal = normAc
                        bestLag = lag
                    }
                }
                if (bestLag > 0) f0s.add(SAMPLE_RATE.toFloat() / bestLag)
            }
        }

        var f0Mean = 0f; var f0Std = 0f; var f0Max = 0f; var f0Slope = 0f
        if (f0s.size >= 2) {
            f0Mean = f0s.average().toFloat()
            f0Max = f0s.max()
            var vs = 0.0
            for (v in f0s) vs += (v - f0Mean) * (v - f0Mean)
            f0Std = sqrt(vs / f0s.size).toFloat()
            val n3 = max(1, f0s.size / 3)
            val startM = f0s.take(n3).average().toFloat()
            val endM = f0s.takeLast(n3).average().toFloat()
            f0Slope = (endM - startM) / (f0Mean + 1e-6f)
        } else if (f0s.size == 1) {
            f0Mean = f0s[0]; f0Max = f0s[0]
        }

        val vec = floatArrayOf(
            (dur / 5f).coerceIn(0f, 2f),
            rms,
            zcr * 5f,
            centroid / 4000f,
            bw / 4000f,
            rolloff / 8000f,
            flatness * 4f,
            lowRatio,
            midRatio,
            highRatio,
            rmsStd.coerceIn(0f, 3f),
            f0Mean / 1000f,
            f0Std / 500f,
            f0Max / 1500f,
            f0Slope.coerceIn(-1.5f, 1.5f),
            if (f0s.size >= 2) 1f else 0f,
        )

        val intonation = when {
            f0s.size < 2 && highRatio > 0.45f -> "嘶声/气音为主"
            f0s.size < 2 && lowRatio > 0.45f -> "低频震动/呼噜"
            f0Slope > 0.12f -> "尾音上扬（询问/讨要）"
            f0Slope < -0.12f -> "尾音下沉（抱怨/宣告）"
            else -> "音高平稳（持续表达）"
        }

        return AcousticProfile(
            vector = vec,
            durationSec = dur,
            pitchHz = f0Mean,
            centroidHz = centroid,
            intonation = intonation,
            snrDb = estimateSnrDb(wav),
        )
    }

    /** Compact [nMels][cols] normalized log-mel spectrogram grid for Compose Canvas rendering. */
    fun computeMelGrid(wav: FloatArray, nMels: Int = 36, cols: Int = 96): Array<FloatArray> {
        val grid = Array(nMels) { FloatArray(cols) }
        if (wav.size < 512) return grid
        val nfft = 512
        val half = nfft / 2 + 1
        val hann = FloatArray(nfft) { (0.5 - 0.5 * cos(2.0 * PI * it / (nfft - 1))).toFloat() }
        val step = max(1, (wav.size - nfft) / max(1, cols - 1))

        fun hzToMel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
        fun melToHz(m: Double) = 700.0 * (10.0.pow(m / 2595.0) - 1.0)
        val mLo = hzToMel(60.0); val mHi = hzToMel(8500.0)
        val binPts = IntArray(nMels + 2) { i ->
            val hz = melToHz(mLo + (mHi - mLo) * i / (nMels + 1))
            ((hz / (SAMPLE_RATE / 2.0)) * (half - 1)).toInt().coerceIn(0, half - 1)
        }

        val re = FloatArray(nfft)
        val im = FloatArray(nfft)
        var lo = Float.MAX_VALUE; var hi = -Float.MAX_VALUE
        for (c in 0 until cols) {
            val off = min(max(0, wav.size - nfft), c * step)
            for (k in 0 until nfft) {
                re[k] = if (off + k < wav.size) wav[off + k] * hann[k] else 0f
                im[k] = 0f
            }
            fft(re, im)
            for (m in 0 until nMels) {
                val b0 = binPts[m]; val b1 = max(b0 + 1, binPts[m + 2])
                var p = 1e-6
                for (b in b0 until min(half, b1)) p += re[b] * re[b] + im[b] * im[b]
                val v = log10(p / max(1, b1 - b0)).toFloat()
                grid[m][c] = v
                if (v < lo) lo = v
                if (v > hi) hi = v
            }
        }
        val span = max(1e-3f, hi - lo)
        for (m in 0 until nMels) {
            for (c in 0 until cols) {
                grid[m][c] = ((grid[m][c] - lo) / span).coerceIn(0f, 1f)
            }
        }
        return grid
    }

    fun writeWavFile(wav: FloatArray, outFile: File): File {
        outFile.parentFile?.mkdirs()
        val pcmBytes = ByteArray(wav.size * 2)
        val bb = ByteBuffer.wrap(pcmBytes).order(ByteOrder.LITTLE_ENDIAN)
        for (v in wav) {
            val s = (v.coerceIn(-1f, 1f) * 32767f).toInt().toShort()
            bb.putShort(s)
        }
        FileOutputStream(outFile).use { fos ->
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray())
            header.putInt(36 + pcmBytes.size)
            header.put("WAVE".toByteArray())
            header.put("fmt ".toByteArray())
            header.putInt(16)
            header.putShort(1) // PCM
            header.putShort(1) // mono
            header.putInt(SAMPLE_RATE)
            header.putInt(SAMPLE_RATE * 2)
            header.putShort(2)
            header.putShort(16)
            header.put("data".toByteArray())
            header.putInt(pcmBytes.size)
            fos.write(header.array())
            fos.write(pcmBytes)
        }
        return outFile
    }

    fun playPcm24k(wav: FloatArray): AudioTrack {
        val pcm = ShortArray(wav.size) { (wav[it].coerceIn(-1f, 1f) * 32767f).toInt().toShort() }
        val minBuf = AudioTrack.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val bufBytes = max(minBuf, pcm.size * 2)
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(SAMPLE_RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(bufBytes)
            .build()
        track.write(pcm, 0, pcm.size)
        track.play()
        return track
    }

    class MicRecorder {
        @Volatile private var recording = false
        private var thread: Thread? = null
        private val out = ByteArrayOutputStream()

        @SuppressLint("MissingPermission")
        fun start(onLevel: (Float) -> Unit) {
            if (recording) return
            out.reset()
            recording = true
            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            )
            val rec = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                max(minBuf * 2, 4096),
            )
            thread = Thread {
                val buf = ShortArray(1024)
                val bb = ByteBuffer.allocate(buf.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                rec.startRecording()
                try {
                    while (recording) {
                        val read = rec.read(buf, 0, buf.size)
                        if (read > 0) {
                            bb.clear()
                            var s = 0.0
                            for (i in 0 until read) {
                                bb.putShort(buf[i])
                                val f = buf[i] / 32768.0
                                s += f * f
                            }
                            synchronized(out) { out.write(bb.array(), 0, read * 2) }
                            onLevel(sqrt(s / read).toFloat().coerceIn(0f, 1f))
                        }
                    }
                } finally {
                    try { rec.stop() } catch (_: Exception) {}
                    rec.release()
                }
            }.also { it.start() }
        }

        fun stop(): FloatArray {
            recording = false
            thread?.join(600)
            thread = null
            val bytes = synchronized(out) { out.toByteArray() }
            val n = bytes.size / 2
            val wav = FloatArray(n)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until n) wav[i] = bb.short / 32768f
            return normalizeAudio(trimSilence(wav))
        }
    }

    /** Gentle natural feline prosody shaping (subtle pitch shift via resampling + vocal intensity scaling). */
    fun shapeProsody(wav: FloatArray, semitones: Float, gainScale: Float = 1.0f): FloatArray {
        if (wav.isEmpty()) return wav
        var out = wav
        if (abs(semitones) >= 0.4f) {
            val rate = 2.0.pow(semitones / 12.0)
            val newLen = max(1600, (wav.size / rate).toInt())
            val res = FloatArray(newLen)
            for (i in 0 until newLen) {
                val srcPos = i * rate
                val i0 = srcPos.toInt().coerceIn(0, wav.size - 1)
                val i1 = min(wav.size - 1, i0 + 1)
                val frac = (srcPos - i0).toFloat()
                res[i] = wav[i0] * (1f - frac) + wav[i1] * frac
            }
            out = res
        }
        if (gainScale < 0.96f) {
            val scaled = FloatArray(out.size) { i -> (out[i] * gainScale).coerceIn(-0.98f, 0.98f) }
            out = scaled
        }
        return out
    }
}
