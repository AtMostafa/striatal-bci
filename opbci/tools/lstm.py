import logging
import numpy as np
import torch
from sklearn.metrics import r2_score

from ..config import defs

rng = defs.rng

def custom_r2_func(y_true, y_pred):
    "$R^2$ value as squared correlation coefficient, as per Gallego, NN 2020"

    mask = np.logical_and(np.logical_not(np.isnan(y_true)),
                          np.logical_not(np.isnan(y_pred)))
    c = np.corrcoef(y_true[mask].T, y_pred[mask].T) ** 2
    return np.diag(c[-int(c.shape[0]/2):,:int(c.shape[1]/2)])

def custom_r2_vaf(y_true, y_pred):
    "$R^2$ value as variance explained"
    mask = np.logical_and(np.logical_not(np.isnan(y_true)),
                          np.logical_not(np.isnan(y_pred)))
    return r2_score(y_true[mask], y_pred[mask])


class LSTM(torch.nn.Module):
    "The LSTM network"
    def __init__(self, dtype, hidden_features=300, input_dims=10, output_dims = 2):
        super().__init__()
        torch.manual_seed(2147483647)
        self.hidden_features = hidden_features
        self.lstm1 = torch.nn.LSTMCell(input_dims, self.hidden_features)
        self.lstm2 = torch.nn.LSTMCell(self.hidden_features, self.hidden_features)
        self.linear = torch.nn.Linear(self.hidden_features, output_dims)
        self.dtype = dtype

    def forward(self, x_in):
        "The forward pass"
        h_t = torch.zeros(1,self.hidden_features).type(self.dtype)
        c_t = torch.zeros(1,self.hidden_features).type(self.dtype)
        h_t2 = torch.zeros(1,self.hidden_features).type(self.dtype)
        c_t2 = torch.zeros(1,self.hidden_features).type(self.dtype)
        outputs = torch.zeros(x_in.shape[0], self.linear.out_features).type(self.dtype)

        for i, time_step in enumerate(x_in.split(1, dim=0)):
            h_t, c_t = self.lstm1(time_step, (h_t, c_t)) # initial hidden and cell states
            h_t2, c_t2 = self.lstm2(h_t, (h_t2, c_t2)) # initial hidden and cell states
            outputs[i] = self.linear(h_t2)
        return outputs

class LSTMDecoder():
    "LSTM Decoder object implemented for time-series "
    def __init__(self, input_dims=40, output_dims = 2):
        torch.manual_seed(2147483647)
        if torch.cuda.is_available():
            self.dtype = torch.cuda.FloatTensor
            self.device = torch.device("cuda:{}".format(0))
        else:
            self.dtype = torch.FloatTensor
            self.device = torch.device("cpu")

        self.model = LSTM(self.dtype, input_dims=input_dims, output_dims=output_dims)
        if self.model.dtype == torch.cuda.FloatTensor:
            self.model = self.model.cuda()
        self.criterion = None
        self.optimizer = None
        self.score = None
        self._fitted = False

    def fit(self, x_train, y_train,
            criterion=None, optimizer=None, l_r=0.001, epochs = 10):
        """
        Train the decoder
        `x_train` and `y_train` of shape: trial x time x [component or output-variable]
        """
        if not criterion:
            self.criterion = torch.nn.MSELoss()
        if not optimizer:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=l_r)

        self.model.train()

        #shuffle trials
        shuffled_ind = rng.permutation(x_train.shape[0])

        for _ in range(epochs):
            for ind in shuffled_ind:
                self.optimizer.zero_grad()

                inputs = torch.from_numpy(x_train[ind, ...]).type(self.dtype)
                labels = torch.from_numpy(y_train[ind, ...]).type(self.dtype)
                mask = torch.logical_not(torch.isnan(labels[:,0]))
                inputs = inputs[mask,:]
                labels = labels[mask,:]
                if labels.shape[0] == 0: #if there are no labels
                    continue

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                if not torch.isnan(loss):
                    loss.backward()
                    self.optimizer.step()

        self._fitted = True
        self.score = None

    def predict(self, x_test, y_test):
        """
        Predict using the decoder and save the prediction score
        `x_test` and `y_test` of shape: trial x time x [component or output-variable]
        """
        if not self._fitted:
            logging.error("Model hasn't trained yet. Run the `fit()` method first.")

        self.model.eval()
        x_test_ = torch.from_numpy(x_test).type(self.dtype)
        y_test_ = torch.from_numpy(y_test).type(self.dtype)

        test_labels = []
        test_pred = []
        for inputs, labels in zip(x_test_, y_test_):  # unravel the batches
            output = self.model(inputs)
            test_pred.append(output.cpu().detach().numpy())
            test_labels.append(labels.cpu().detach().numpy())

        pred = np.concatenate(test_pred, axis=0)
        label = np.concatenate(test_labels, axis=0)
        self.score = custom_r2_func(pred,label)

        return pred, label


class GroupedLSTM():
    """Many independent single-layer LSTM regressors trained at once: one for every pair of an input
    signal (e.g. a unit's rate) and a target (e.g. the observed target and its null copies).

    Every pair has its own weights (stacked along a leading group axis) and its own linear readout,
    and the loss is the sum of the per-pair MSEs, so pairs never share a gradient or an Adam state:
    training them together gives the same result as training them one by one.

    Inputs are z-scored per signal and targets per target, with the training statistics. Target bins
    that are NaN (e.g. padding at the end of a trial) are left out of the loss. Pairs are processed in
    chunks of about `group_chunk` and segments in minibatches of `batch_size`, which bound GPU memory.
    """
    def __init__(self, hidden=8, epochs=15, l_r=0.01, batch_size=32, group_chunk=2048, seed=2147483647):
        self.hidden = hidden
        self.epochs = epochs
        self.l_r = l_r
        self.batch_size = batch_size
        self.group_chunk = group_chunk
        self.seed = seed
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.params = []
        self.x_stats = None
        self.y_stats = None
        self.n_targets = None

    def _init_params(self, n_groups, generator):
        bound = 1 / np.sqrt(self.hidden)
        shapes = dict(w_ih=(n_groups, 4 * self.hidden), w_hh=(n_groups, 4 * self.hidden, self.hidden),
                      bias=(n_groups, 4 * self.hidden), w_out=(n_groups, self.hidden), b_out=(n_groups,))
        return {name: ((torch.rand(shape, generator=generator, device=self.device) * 2 - 1) * bound).requires_grad_()
                for name, shape in shapes.items()}

    def _forward(self, weights, x_in):
        "`x_in`: group x segment x time (one input feature) -> prediction of the same shape"
        n_groups, n_segments, n_bins = x_in.shape
        hid = torch.zeros(n_groups, n_segments, self.hidden, device=self.device)
        cell = torch.zeros_like(hid)
        w_ih, bias = weights['w_ih'][:, None, :], weights['bias'][:, None, :]
        outputs = []
        for step in range(n_bins):
            gates = x_in[:, :, step, None] * w_ih + bias + torch.bmm(hid, weights['w_hh'].transpose(1, 2))
            in_gate, forget_gate, cand, out_gate = gates.chunk(4, dim=-1)
            cell = torch.sigmoid(forget_gate) * cell + torch.sigmoid(in_gate) * torch.tanh(cand)
            hid = torch.sigmoid(out_gate) * torch.tanh(cell)
            outputs.append(torch.einsum('gbh,gh->gb', hid, weights['w_out']) + weights['b_out'][:, None])
        return torch.stack(outputs, dim=-1)

    def _unit_chunks(self, n_inputs):
        per_chunk = max(1, self.group_chunk // self.n_targets)
        return [slice(first, min(first + per_chunk, n_inputs)) for first in range(0, n_inputs, per_chunk)]

    def _expand(self, x_chunk):
        "inputs of a chunk, repeated for every target: (input * target) x segment x time"
        return torch.as_tensor(x_chunk, dtype=torch.float32, device=self.device).repeat_interleave(self.n_targets, dim=0)

    def fit(self, x_train, y_train):
        """`x_train`: input x segment x time; `y_train`: target x segment x time (NaN = ignored).
        Trains one LSTM per (input, target) pair."""
        self.n_targets = len(y_train)
        self.x_stats = (x_train.mean(axis=(1, 2), keepdims=True), x_train.std(axis=(1, 2), keepdims=True) + 1e-8)
        self.y_stats = (np.nanmean(y_train, axis=(1, 2), keepdims=True), np.nanstd(y_train, axis=(1, 2), keepdims=True) + 1e-8)
        x_norm = (x_train - self.x_stats[0]) / self.x_stats[1]
        y_norm = torch.as_tensor((y_train - self.y_stats[0]) / self.y_stats[1], dtype=torch.float32, device=self.device)
        mask = ~torch.isnan(y_norm)
        y_norm = torch.nan_to_num(y_norm)
        n_segments = x_train.shape[1]
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        batch_rng = np.random.default_rng(self.seed)

        self.params = []
        for chunk in self._unit_chunks(len(x_train)):
            x_chunk = self._expand(x_norm[chunk])
            n_inputs = chunk.stop - chunk.start
            weights = self._init_params(len(x_chunk), generator)
            optimizer = torch.optim.Adam(weights.values(), lr=self.l_r)
            for _ in range(self.epochs):
                order = batch_rng.permutation(n_segments)
                for batch in np.array_split(order, max(1, n_segments // self.batch_size)):
                    optimizer.zero_grad()
                    pred = self._forward(weights, x_chunk[:, batch])
                    batch_mask = mask[:, batch].repeat(n_inputs, 1, 1)
                    error = (pred - y_norm[:, batch].repeat(n_inputs, 1, 1)) ** 2 * batch_mask
                    # sum over pairs of each pair's masked MSE: pairs stay independent
                    loss = (error.sum(dim=(1, 2)) / batch_mask.sum(dim=(1, 2)).clamp(min=1)).sum()
                    loss.backward()
                    optimizer.step()
            self.params.append({name: value.detach() for name, value in weights.items()})
        return self

    def predict(self, x_test):
        """`x_test`: input x segment x time -> input x target x segment x time, in target units."""
        x_norm = (x_test - self.x_stats[0]) / self.x_stats[1]
        pred = []
        with torch.no_grad():
            for chunk, weights in zip(self._unit_chunks(len(x_test)), self.params):
                out = self._forward(weights, self._expand(x_norm[chunk])).cpu().numpy()
                pred.append(out.reshape(chunk.stop - chunk.start, self.n_targets, *out.shape[1:]))
        return np.concatenate(pred) * self.y_stats[1][None] + self.y_stats[0][None]


if __name__ == "__main__":
    x = np.random.rand(50, 1000, 40)
    y = np.sin(x**2+2)*x**2
    y[:2,:10,:] = np.nan
    y = y[..., :3]
    model = LSTMDecoder(40, 3)
    model.fit(x,y)
    pr, lab = model.predict(x,y)
    print(model.score)
