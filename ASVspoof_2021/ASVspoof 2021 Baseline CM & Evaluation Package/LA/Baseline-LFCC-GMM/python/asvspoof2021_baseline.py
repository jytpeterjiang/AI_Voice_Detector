from gmm import train_gmm
import pickle
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


# configs - feature extraction e.g., LFCC or CQCC
features = 'lfcc'

# configs - GMM parameters
ncomp = 512

# The legacy cache and its checkpoints may contain initialization-only parameters.
em_cache = Path('gmm_LA_lfcc_em.pkl')
scoring_model = Path('gmm_lfcc_asvspoof21_la.pkl')

# configs - train & dev data - if you change these datasets
db_folder = '/path/to/ASVspoof_root/'
train_folders = [db_folder + 'LA/ASVspoof2019_LA_train/flac/']  # [db_folder + 'LA/ASVspoof2019_LA_train/flac/', db_folder + 'LA/ASVspoof2019_LA_dev/flac/']
train_keys = [db_folder + 'LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt']  # [db_folder + 'LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt', db_folder + 'LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trn.txt']

audio_ext = '.flac'

# Publish each pickle only after both class models and the write are complete.
with TemporaryDirectory(dir='.') as staging:
    staged = Path(staging) / 'model.pkl'
    if not em_cache.exists():
        parameters = {}
        for label, key in (('bonafide', 'bona'), ('spoof', 'spoof')):
            model = train_gmm(data_label=label, features=features,
                              train_keys=train_keys, train_folders=train_folders,
                              audio_ext=audio_ext, dict_file=str(em_cache),
                              ncomp=ncomp, init_only=False)
            parameters[key] = model._get_parameters()
        with staged.open('wb') as stream:
            pickle.dump(parameters, stream)
        staged.replace(em_cache)

    copyfile(em_cache, staged)
    staged.replace(scoring_model)

