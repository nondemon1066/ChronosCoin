import multiprocessing as mp
import requests
from tqdm import tqdm


def worker_test_proxy(proxy):
    try:
        params = {'pair': 'ETHUSDT', 'contractType': 'PERPETUAL', 'interval': '1m', 'startTime': 1611504000000,
                  'limit': 1500, 'endTime': 1611590399000}
        requests.get('https://fapi.binance.com/fapi/v1/continuousKlines', params=params, proxies={'http': proxy},
                     timeout=3)
        return proxy
    except:
        print('inv proxy:', proxy)
        return None


class ProxyPool:
    def __init__(self, proxy_lst, manager):
        self.queue = manager.Queue()
        self.queue.put(None)
        with mp.Pool(mp.cpu_count()) as p:
            valid_proxy_lst = list(tqdm(p.imap(worker_test_proxy, proxy_lst), total=len(proxy_lst)))
        valid_proxy_lst = [i for i in valid_proxy_lst if i is not None]
        for proxy in valid_proxy_lst:
            self.queue.put(proxy)
        print('num proxy:', len(proxy_lst))
        print('num valid proxy:', len(valid_proxy_lst))
        self.init_proxy_pool = [None] + valid_proxy_lst

    def __len__(self):
        return len(self.init_proxy_pool)

    def get_proxy(self):
        return self.queue.get(block=True)

    def put_proxy(self, proxy):
        self.queue.put(proxy)
