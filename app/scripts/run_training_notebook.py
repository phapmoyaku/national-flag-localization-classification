"""Execute the actual notebook cells and persist their real output after each cell."""
import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback


class Tee(io.TextIOBase):
    def __init__(self,stream,capture,log):self.stream,self.capture,self.log=stream,capture,log
    def write(self,value):
        self.capture.write(value);self.stream.write(value);self.stream.flush()
        self.log.write(value);self.log.flush();return len(value)
    def flush(self):self.stream.flush()
    def reconfigure(self,**kwargs):
        if hasattr(self.stream,'reconfigure'):self.stream.reconfigure(**kwargs)


def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-test',action='store_true')
    parser.add_argument('--notebook',default='hog_hsv_svm/flag_recognition.ipynb')
    parser.add_argument('--from-code-cell',type=int,default=1,help='Resume at a numbered code cell; retain previous recorded outputs')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    # The CLI saves charts into cell outputs without opening desktop plot windows.
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.final_test:os.environ['FLAG_FINAL_TEST']='1'
    path=(root/args.notebook).resolve()
    if not path.is_relative_to(root):raise ValueError('Notebook must be inside the project')
    notebook=json.loads(path.read_text(encoding='utf-8'))
    if not 1<=args.from_code_cell<=sum(c['cell_type']=='code' for c in notebook['cells']):
        raise ValueError('Invalid code cell number')
    log_path=root/notebook.get('metadata',{}).get('artifact_directory','reports/execution')/'training_execution.log'
    if not log_path.resolve().is_relative_to(root):raise ValueError('Log must be inside the project')
    log_path.parent.mkdir(parents=True,exist_ok=True)
    log=log_path.open('a',encoding='utf-8')
    log.write('\nRUN '+time.strftime('%Y-%m-%d %H:%M:%S')+' final_test='+str(args.final_test)+'\n')
    namespace={'__name__':'__main__'}
    counter=0
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        counter+=1
        if counter<args.from_code_cell:continue
        capture=io.StringIO();start=time.time()
        figures_before=len(namespace.get('_NOTEBOOK_FIGURES',[]))
        print(f'Executing notebook cell {counter}',flush=True)
        cell['execution_count']=counter;cell['outputs']=[]
        try:
            with contextlib.redirect_stdout(Tee(sys.stdout,capture,log)),contextlib.redirect_stderr(Tee(sys.stderr,capture,log)):
                source=''.join(cell['source'])
                if cell.get('metadata',{}).get('module_fragment'):
                    header,_,body=source.partition('\n')
                    namespace['_hog_module_magic'](header.removeprefix('%%hog_module '),body)
                else:
                    exec(compile(source,str(path)+f':cell{counter}','exec'),namespace)
        except BaseException as exc:
            cell['outputs']=[dict(output_type='stream',name='stdout',text=capture.getvalue().splitlines(True)),
                dict(output_type='error',ename=type(exc).__name__,evalue=str(exc),traceback=traceback.format_exc().splitlines())]
            path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
            raise
        cell['outputs']=[dict(output_type='stream',name='stdout',text=capture.getvalue().splitlines(True))]
        for figure_path in namespace.get('_NOTEBOOK_FIGURES',[])[figures_before:]:
            figure_path=Path(figure_path).resolve()
            if not figure_path.is_relative_to(root):
                raise ValueError('Notebook figure must be inside the project')
            cell['outputs'].append(dict(output_type='display_data',metadata={},data={
                'image/png':base64.b64encode(figure_path.read_bytes()).decode('ascii'),
                'text/plain':[figure_path.name],
            }))
        cell.setdefault('metadata',{})['execution_seconds']=round(time.time()-start,3)
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print('Notebook execution complete.',flush=True)
    log.close()


if __name__=='__main__':main()
