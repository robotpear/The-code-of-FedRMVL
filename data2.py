import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler


class Client_data(Dataset):
    """
    Load single-view data for each client and introduce conflict by shuffling labels in the test set.
    """

    def __init__(self, root, view, train=True, add_noise=False, sigma=1, noise_ratio=0.8, add_conflict=False, conflict_ratio=0.5):
        """
        :param root: data name and path
        :param view: which view of the data to load
        :param train: load training set or test set
        :param add_noise: whether to add Gaussian noise
        :param sigma: standard deviation of the Gaussian noise
        :param noise_ratio: the proportion of test samples to add noise to (default is 50%)
        :param conflict_ratio: proportion of test samples to randomly shuffle labels to create conflicts
        """
        super(Client_data, self).__init__()
        self.root = root
        self.train = train
        self.view = view
        data_path = self.root + '.mat'

        dataset = sio.loadmat(data_path)
        
        if train:
            self.X = normalize(dataset['x' + str(self.view) + '_train'])
            y = dataset['gt_train']
            
            if add_noise:
                num_samples = len(self.X)
                noise_indices = np.random.choice(num_samples, size=int(noise_ratio * num_samples), replace=False)
            
                for i in noise_indices:
                    # Add Gaussian noise to the selected samples
                    self.X[i] += np.random.normal(0, sigma, self.X[i].shape)
            
            # Shuffle labels to introduce conflicts
            # if add_conflict == True and self.view == 1 or 2:
                
            #     if not train and conflict_ratio > 0:
            #         num_conflicts = int(conflict_ratio * len(y))
            #         conflict_indices = np.random.choice(len(y), num_conflicts, replace=False)
            #         original_labels = y[conflict_indices].copy()

            #     for idx in conflict_indices:
            #         # Randomly select a different label for conflict
            #         possible_labels = list(set(y.flatten()) - {y[idx][0]})
            #         y[idx][0] = np.random.choice(possible_labels)

            
        else:
            self.X = normalize(dataset['x' + str(self.view) + '_test'])
            y = dataset['gt_test']

            # If adding noise to the test set
            # if add_noise:
            #     num_samples = len(self.X)
            #     noise_indices = np.random.choice(num_samples, size=int(noise_ratio * num_samples), replace=False)
            
            #     for i in noise_indices:
            #         # Add Gaussian noise to the selected samples
            #         self.X[i] += np.random.normal(0, sigma, self.X[i].shape)
            
            # # Shuffle labels to introduce conflicts
            # if add_conflict ==True and self.view == 1 or 2:
            #     if not train and conflict_ratio > 0:
            #         num_conflicts = int(conflict_ratio * len(y))
            #         conflict_indices = np.random.choice(len(y), num_conflicts, replace=False)
            #         original_labels = y[conflict_indices].copy()

            #     for idx in conflict_indices:
            #         # Randomly select a different label for conflict
            #         possible_labels = list(set(y.flatten()) - {y[idx][0]})
            #         y[idx][0] = np.random.choice(possible_labels)

        # Ensure labels start from 0
        if np.min(y) == 1:
            y = y - 1
        tmp = np.zeros(y.shape[0])
        y = np.reshape(y, np.shape(tmp))
        self.y = y

    def __getitem__(self, index):
        data = (self.X[index]).astype(np.float32)
        target = self.y[index]
        return data, target

    def __len__(self):
        return len(self.X)
    



def normalize(x, min=0):
    if min == 0:
        scaler = MinMaxScaler((0, 1))
    else:  # min=-1
        scaler = MinMaxScaler((-1, 1))
    norm_x = scaler.fit_transform(x)
    return norm_x

