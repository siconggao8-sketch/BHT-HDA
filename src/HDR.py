from util.config import OptionConf
from util.dataSplit import *
from multiprocessing import Process, Manager
from util.io import FileIO
from time import strftime, localtime, time
import pandas as pd
import numpy as np

# Intel MKL is optional — only used to pin threads during cross-validation.
# Falls back gracefully on AMD CPUs / non-Intel environments.
try:
    import mkl

    _HAS_MKL = True
except ImportError:
    _HAS_MKL = False
class HDR(object):
    def __init__(self,config):
        self.trainingData = []  # training data
        self.testData = []  # testData
        self.measure = []
        self.config =config
        self.ratingConfig = OptionConf(config['ratings.setup'])#导入评分配置
        if self.config.contains('evaluation.setup'):#检查评估配置
            self.evaluation = OptionConf(config['evaluation.setup'])#导入评估配置
            self.trainingData = FileIO.loadDataSet(config, config['datapath'])#导入训练数据

        else:
            print('Wrong configuration of evaluation!')
            exit(-1)

        print('Reading data and preprocessing...')

    def execute(self):
        #import the model module
        importStr = 'from ' + self.config['model.name'] + ' import ' + self.config['model.name']
        exec (importStr)#执行import语句，导入指定的模型类
        if self.evaluation.contains('-cv'):
            k = int(self.evaluation['-cv'])#导入折叠数
            if k < 2 or k > 10: #limit to 2-10 fold cross validation
                print("k for cross-validation should not be greater than 10 or less than 2")
                exit(-1)
            if _HAS_MKL:
                mkl.set_num_threads(max(1, mkl.get_max_threads() // k))
            #create the manager for communication among multiple processes
            manager = Manager()#进程管理器
            mDict = manager.dict()#使用字典共享进程，存储进程结果
            i = 1
            tasks = []
            for train,test in DataSplit.crossValidation(self.trainingData,k):#交叉验证
                fold = '['+str(i)+']'
                recommender = self.config['model.name'] + "(self.config,train,test,fold)"
               #create the process
                p = Process(target=run,args=(mDict,eval(recommender),i))
                tasks.append(p)
                i+=1
            #start the processes
            for p in tasks:
                p.start()
                if not self.evaluation.contains('-p'):
                    p.join()
            #wait until all processes are completed
            if self.evaluation.contains('-p'):
                for p in tasks:
                    p.join()
            #compute the average error of k-fold cross validation
            self.measure = [mDict[i] for i in range(1, k + 1) if i in mDict]
            res = []
            for i in range(len(self.measure[0])):
                measure = self.measure[0][i].split(':')[0]
                total = 0
                for j in range(k):
                    total += float(self.measure[j][i].split(':')[1])
                res.append(measure + ':' + str(total / k) + '\n')
            #output result
            currentTime = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
            outDir = OptionConf(self.config['output.setup'])['-dir']
            fileName = self.config['model.name'] +'@'+currentTime+'-'+str(k)+'-fold-cv' + '.txt'
            FileIO.writeFile(outDir,fileName,res)
            print('The result of %d-fold cross validation:\n%s' %(k,''.join(res)))
        else:
 
            recommender = self.config['model.name'] + '(self.config,self.trainingData,self.testData)'
            eval(recommender).execute()


def run(measure,algor,order):
    measure[order] = algor.execute()