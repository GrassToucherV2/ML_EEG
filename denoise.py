import pywt
import numpy as np
import mne
from mne.preprocessing import ICA, create_eog_epochs, Xdawn

wavelets = ['db4', 'db6', 'db8',
            'sym4', 'sym5', 'sym8',
            'coif3', 'coif5',
            'bior3.5', 'bior4.4',
            'dmey']

def wavelet_denoise_epoch(epoch, wavelet=wavelets[0], level=None, threshold_method='hard'):
    denoised = []
    for ch in epoch:
        coeffs = pywt.wavedec(ch, wavelet, level=level)
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        thresh = sigma * np.sqrt(2 * np.log(len(ch)))
        new_coeffs = [coeffs[0]]
        for c in coeffs[1:]:
            new_coeffs.append(pywt.threshold(c, value=thresh, mode=threshold_method))
        rec = pywt.waverec(new_coeffs, wavelet)
        denoised.append(rec[:len(ch)])  # crop to original length
    return np.stack(denoised, axis=0)  # shape (n_channels, n_times)


def wavelet_denoise_raw(raw, wavelet='db4', level=None, threshold_method='hard'):
    raw_copy = raw.copy()
    data = raw_copy.get_data()  # (n_channels, n_times)
    denoised_data = []

    for ch_idx in range(data.shape[0]):
        ch_data = data[ch_idx][np.newaxis, :]  # shape (1, n_times)
        denoised_ch = wavelet_denoise_epoch(ch_data, wavelet, level, threshold_method)[0]
        denoised_data.append(denoised_ch)

    raw_copy._data = np.stack(denoised_data)
    return raw_copy

