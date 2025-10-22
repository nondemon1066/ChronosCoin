import numpy as np
import torch

class ConcatenatedSafetensor:
    def __init__(self, safetensors):
        self.safetensors = safetensors
        self.shapes = []
        for safetensor in safetensors:
            self.shapes.append(tuple(safetensor.shape))
        assert len(set([i[1:] for i in self.shapes])) == 1
        self.length = sum(s[0] for s in self.shapes)
        self.arange = torch.arange(self.length)
    
    @property
    def shape(self):
        base_shape = list(self.shapes[0])
        base_shape[0] = self.length
        return tuple(base_shape)

    def __len__(self):
        return self.length
    
    def __getitem__(self, key):
        if isinstance(key, slice):
            slice_obj = key
            return self._get_slice(slice_obj)
        elif isinstance(key, int):
            _len = len(self)
            if key < 0:
                key += _len
            if not (0 <= key < _len):
                raise IndexError("Index out of range")
            slice_obj = slice(key, key + 1)
            return self._get_slice(slice_obj).squeeze(0)
        elif isinstance(key, (np.ndarray, torch.Tensor, list)):
            return self._get_indices(key)
        else:
            raise TypeError("Invalid key type")
        
    def _get_empty_return(self):
        empty_shape = list(self.shapes[0])
        empty_shape[0] = 0
        return torch.empty(empty_shape, dtype=self.safetensors[0].dtype)    
    
    def _get_slice(self, slice_obj):
        start, stop, step = slice_obj.indices(self.shape[0])
        assert step == 1, "Step must be 1"
        result_chunks = []
        current_offset = 0
        for i, safetensor in enumerate(self.safetensors):
            tensor_size = self.shapes[i][0]
            current_end = current_offset + tensor_size
            if current_offset < stop and current_end > start:
                local_start = max(0, start - current_offset)
                local_end = min(tensor_size, stop - current_offset)
                chunk = safetensor[local_start:local_end]
                result_chunks.append(chunk)
            current_offset = current_end
        if result_chunks:
            return torch.cat(result_chunks, dim=0)
        else:
            empty_shape = list(self.shapes[0])
            empty_shape[0] = 0
            return torch.empty(empty_shape)
