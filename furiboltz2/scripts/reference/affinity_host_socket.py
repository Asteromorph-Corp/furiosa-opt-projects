"""Private resident writer boundary; unchanged upstream writer functions."""
import json
from pathlib import Path
import socket
import sys
import threading
import traceback
from contextlib import redirect_stdout


def start(path, lock):
    endpoint=Path(path)
    listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    listener.bind(str(endpoint));endpoint.chmod(0o600);listener.listen(1)
    def serve():
        import torch
        torch.set_grad_enabled(False)
        while True:
            connection,_=listener.accept()
            with connection:
                stream=connection.makefile('rwb')
                try:
                    request=json.loads(stream.readline())
                    expected={'features','capture','out','output_format','write_pae','write_pde','precision'}
                    if set(request)!=expected:raise ValueError('invalid resident writer request')
                    if type(request['write_pae']) is not bool or type(request['write_pde']) is not bool:raise ValueError('invalid writer flags')
                    with lock,redirect_stdout(sys.stderr):
                        from bridge import load_capture,write_prediction
                        from precision import output_metadata
                        metadata,prediction,affinity=load_capture(Path(request['capture']))
                        policy=output_metadata(metadata,request['precision']) if request['precision'] is not None else None
                        files=write_prediction(Path(request['features']),prediction,Path(request['out']),
                            request['output_format'],request['write_pae'],request['write_pde'],affinity,policy)
                    reply=dict(ok=True,files=files)
                except Exception as error:
                    traceback.print_exc(file=sys.stderr);reply=dict(ok=False,error=repr(error))
                stream.write((json.dumps(reply)+'\n').encode());stream.flush()
    thread=threading.Thread(target=serve,daemon=True);thread.start()
    return listener
