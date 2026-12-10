
import tensorflow as tf

SR, N_FFT, WIN, HOP = 16000, 512, 400, 160      # cửa sổ 25 ms, bước 10 ms
N_MELS, FMIN, FMAX  = 64, 50.0, 8000.0
_MEL = tf.signal.linear_to_mel_weight_matrix(N_MELS, N_FFT // 2 + 1, SR, FMIN, FMAX)

def logmel(wave):
    """wave: float32 [..., 16000] trong [-1, 1]  ->  log-Mel [..., 98, 64]"""
    stft = tf.signal.stft(wave, frame_length=WIN, frame_step=HOP, fft_length=N_FFT)
    mel = tf.tensordot(tf.abs(stft) ** 2, _MEL, 1)
    return tf.math.log(mel + 1e-6)
