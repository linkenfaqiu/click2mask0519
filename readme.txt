如果出现：
httpcore.ConnectError: [Errno 111] Connection refused
就输入：
export NO_PROXY=127.0.0.1,localhost,0.0.0.0
export no_proxy=127.0.0.1,localhost,0.0.0.0
至少让本地地址不要走代理。


ps -ef | grep app.py