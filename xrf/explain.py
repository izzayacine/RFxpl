
import resource
from types import SimpleNamespace

import numpy as np

from .encode import SATEncoder, MXEncoder

from pysat.examples.hitman import Hitman
from pysat.formula import CNF, WCNF, IDPool
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from pysat.examples.lbx import LBX
from pysat.examples.mcsls import MCSls
from pysat.examples.rc2 import RC2
from pysat.pb import PBEnc

from .mxreason import MXReasoner, ClassEnc
from ortools.sat.python import cp_model

#
#==============================================================================
class SATExplainer(object):
    """
        An SAT-inspired minimal explanation extractor for Random Forest models.
    """

    def __init__(self, encoding, inps, preamble, target_name, verb=1):
        """
            Constructor.
        """
        self.enc = encoding
        self.inps = inps  # input (feature value) variables
        self.target_name = target_name
        self.preamble = preamble
        self.verbose = verb
        self.slv = None
        self.cnf = None
      
    def prepare_selectors(self, sample):
        # adapt the solver to deal with the current sample
        self.cnf = self.enc.cnf.copy()
        #self.csel = []
        self.assums = []  # var selectors to be used as assumptions
        self.sel2fid = {}  # selectors to original feature ids
        self.sel2vid = {}  # selectors to categorical feature ids
        self.sel2v = {} # selectors to (categorical/interval) values
        self.in2Iid = [] # input-data to interval/cat-value id
               
        # preparing the selectors
        for i, (inp, val) in enumerate(zip(self.inps, sample), 1):
            if '_' in inp:
                # binarized (OHE) features
                assert (inp not in self.enc.intvs)
                
                feat = inp.split('_')[0]
                selv = self.enc.newVar('selv_{0}'.format(feat))
            
                self.assums.append(selv)   
                if selv not in self.sel2fid:
                    self.sel2fid[selv] = int(feat[1:])
                    self.sel2vid[selv] = [i - 1]
                else:
                    self.sel2vid[selv].append(i - 1)
                    
                p = self.enc.newVar(inp) 
                if not val: # val == 0.
                    p = -p
                else:
                    self.sel2v[selv] = p
                    self.in2Iid.append(int(j))
                    
                self.cnf.append([-selv, p])
                #self.enc.printLits([-selv, p])
                    
            elif len(self.enc.intvs[inp]):        
                v = next((intv for intv in self.enc.intvs[inp] if intv >= val), None)     
                assert(v is not None)
                
                selv = self.enc.newVar('selv_{0}'.format(inp))     
                self.assums.append(selv)  
                
                assert (selv not in self.sel2fid)
                self.sel2fid[selv] = int(inp[1:])
                self.sel2vid[selv] = [i - 1]
                            
                for j,p in enumerate(self.enc.ivars[inp]):
                    cl = [-selv]
                    if j == self.enc.imaps[inp][v]:
                        self.in2Iid.append(j)
                        cl += [p]
                        self.sel2v[selv] = p
                    else:
                        cl += [-p]
                    
                    self.cnf.append(cl)
                    #self.enc.printLits(cl)
            else:
                self.in2Iid.append(None)
        
    
    def explain(self, sample, xtype='abd', smallest=False):
        """
            Hypotheses minimization.
        """
        if self.verbose:
            pred = self.target_name[self.enc.target]
            print('  explaining:  "IF {0} THEN class={1}"'.format(' AND '.join(self.preamble), pred))
                    
        
        self.time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime
        
        self.prepare_selectors(sample)
        
        if xtype == 'abd':
            # abductive (PI-) explanation
            expl = self.compute_axp(smallest) 
        else:
            # contrastive explanation
            expl = self.compute_cxp(smallest)
 
        self.time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime - self.time
    
        # clear cnf
        del self.cnf
        self.cnf = None
        # delete sat solver
        if self.slv:
            self.slv.delete()
        self.slv = None
        
        if self.verbose:
            print('  time: {0:.3f}'.format(self.time))

        return expl    

    def compute_axp(self, smallest=False):
        """
            Compute an Abductive eXplanation
        """         
        self.assums = sorted(set(self.assums))
        if self.verbose:
            print('  # hypos:', len(self.assums))   
        
        #create a SAT solver
        self.slv = Solver(name="glucose3")
        
        # pass a CNF formula
        self.slv.append_formula(self.cnf)    
        
        if not smallest:
            #minimal()
            self._mus()
        else:
            self._mmus()

        expl = sorted([self.sel2fid[h] for h in self.assums if h>0 ])
        assert len(expl), 'Abductive explanation cannot be an empty-set! otherwise RF fcn is const, i.e. predicts only one class'
        
        if self.verbose:
            print("expl-selctors: ", expl)
            preamble = [self.preamble[i] for i in expl]
            print('  explanation: "IF {0} THEN class={1}"'.format(' AND '.join(preamble), self.target_name[self.enc.target]))
            print('  # hypos left:', len(expl))
            
        return expl
    
    
    def _mus(self):
        # simple deletion-based linear search for extracting an MUS (AXp)
        for i, p in enumerate(self.assums):
            to_test = self.assums[:i] + self.assums[(i + 1):] + [-p, -self.sel2v[p]]
            sat = self.slv.solve(assumptions=to_test)
            if not sat:
                self.assums[i] = -p         
        return [p for p in self.assums if p>0]
    

    def _mmus(self):
        """
            Compute a cardinality-minimal abductive explanation.
        """

        with Hitman(bootstrap_with=[[i for i in range(len(self.assums)) ]]) as hitman:
            # computing unit-size MCSes
            for i, hypo in enumerate(self.assums):
                to_test = self.assums[:i] + self.assums[(i + 1):]
                if self.slv.solve(assumptions=to_test):
                    hitman.hit([i])
            
            # main loop
            iters = 0
            while True:
                hset = hitman.get()
                iters += 1

                if self.verbose > 1:
                    print('iter:', iters)
                    print('cand:', hset)
                
                if self.slv.solve(assumptions=[self.assums[i] for i in hset]):
                    to_hit = []
                    satisfied, unsatisfied = [], []

                    removed = list(set(range(len(self.assums))).difference(set(hset)))
                    model = self.slv.get_model()
                    for h in removed:
                        # assert '_' not in self.inps[self.sel2fid[self.assums[h]]]
                        # categorical data are not handled
                        if model[abs(self.assums[h]) - 1] != self.assums[h]:
                            unsatisfied.append(h)
                        else:
                            hset.append(h)
                    # print(unsatisfied, hset)
                    # computing an MCS (expensive)
                    for h in unsatisfied:
                        to_test = [self.assums[i] for i in hset] + [self.assums[h]]
                        if self.slv.solve(assumptions = to_test):
                            hset.append(h)
                        else:
                            to_hit.append(h)

                    if self.verbose > 1:
                        print('coex:', to_hit)

                    hitman.hit(to_hit)
                else:
                    for i in range(len(self.assums)):
                        if i not in hset:
                            self.assums[i] = -self.assums[i]
                    #self.assums = [self.assums[i] for i in hset]
                    break
                    
        return [p for p in self.assums if p>0]            

    
        
    def compute_cxp(self, smallest=False):
        """
            Compute a Contrastive eXplanation
        """         
        self.assums = sorted(set(self.assums))
        if self.verbose:
            print('  # hypos:', len(self.assums))   
        
        if not smallest:
            expl = self._mcs()
        else:
            expl = self._mmcs()
       
        expl = sorted(expl)
        assert len(expl), 'Contrastive explanation cannot be an empty-set!'         
        if self.verbose:
            print("expl-selctors: ", expl)
            preamble = [self.preamble[i] for i in expl]
            pred = self.target_name[self.enc.target]
            print(f'  explanation: "IF {" AND ".join([f"¬({p})" for p in preamble])} THEN class ≠ {pred}"')
            
        return expl
    
    
    def _mcs(self):
        """
            compute (minimal) CXp
        """
        wcnf = WCNF()
        for cl in self.cnf:
            wcnf.append(cl)    
        for p in self.assums:
            wcnf.append([p], weight=1)
            
        # mcs solver
        self.slv = LBX(wcnf, use_cld=True, solver_name='g3')
        mcs = self.slv.compute()
        #expl = sorted([self.sel2fid[self.assums[i-1]] for i in mcs])
        
        return [self.sel2fid[self.assums[i-1]] for i in mcs]
        
        
    def _mmcs(self):
        """
            compute minimum/smallest CXp
        """
        wcnf = WCNF()
        for cl in self.cnf:
            wcnf.append(cl)    
        for p in self.assums:
            wcnf.append([p], weight=1)
            
        # mxsat solver
        self.slv = RC2(wcnf)
        model = self.slv.compute()
        model = [p for p in model if abs(p) in self.assums]            
        #expl = sorted([self.sel2fid[-p] for p in model if p<0 ])
        
        return [self.sel2fid[-p] for p in model if p<0]
            
    
    def enumerate(self, sample, xtype='con', smallest=False, xnum=10):
        """
            list all CXp's or AXp's
        """
        
        time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime
        
        if 'assums' not in dir(self):
            self.prepare_selectors(sample)
            self.assums = sorted(set(self.assums))
            #
        
        if xtype == 'abd':
            expls = self._enumus(self.slv, xnum, smallest)
        else:
            expls = self._enumcs(self.slv, xnum, smallest)
            
        time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime - time 
        if self.verbose:
            print('c expl time: {0:.3f}'.format(time))
        #
        #self.slv.delete()
        #self.slv = None
        return expls
    
    def enumerate2(self, sample, xtype='con', smallest=False, xnum=10):
        """
            list all CXp's or AXp's
        """
        
        time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime
        
        if 'assums' not in dir(self):
            self.prepare_selectors(sample)
            self.assums = sorted(set(self.assums))
            #
        
        if xtype == 'abd':
            for expl in self._enumus2(self.slv, xnum, smallest):
                yield expl
        else:
            for expl in self._enumcs(self.slv, xnum, smallest):
                yield expl
            
        time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime - time 
        if self.verbose:
            print('c expl time: {0:.3f}'.format(time))
#         #
#         #self.slv.delete()
#         #self.slv = None
#         return expls    
        
        
    def _enumus(self,  oracle, xnum, smallest=False):
        """
            marco-based algo for AXp's enumeration
        """
        expls = [] # AXp's
        duals = [] # CXp's
        
        if oracle is None:
            oracle = Solver(name="glucose3")
            oracle.append_formula(self.cnf)
            
            wcnf = WCNF()
            for cl in self.cnf:
                wcnf.append(cl)
            for h in self.assums:
                wcnf.append([h], weight=1)                
            xmcs = MCSls(wcnf, use_cld=True, solver_name='g3')
             
        def reduce_coxp(hset, unsatisfied):
            to_hit = []
            to_hit = xmcs.compute(enable=[i+1 for i in hset])
            xmcs.block(to_hit)
            assert (to_hit)
            # expl = [self.sel2fid[self.assums[i-1]] for i in mcs]
            to_hit = [h-1 for h in to_hit]             
#            # linear search
#             for h in unsatisfied:
#                 to_test = [self.assums[i] for i in hset] + [self.assums[h]]
#                 if oracle.solve(assumptions = to_test):
#                     hset.append(h)
#                 else:
#                     to_hit.append(h)                    
            return to_hit

        
        with Hitman(bootstrap_with=[[i for i in range(len(self.assums))]], htype='sorted' if smallest else 'lbx') as hitman:
            # computing unit-size MCSes
            for i, hypo in enumerate(self.assums):
                to_test = self.assums[:i] + self.assums[(i + 1):]
                if oracle.solve(assumptions=to_test):
                    hitman.hit([i])
                    duals.append([self.sel2fid[hypo]])
            
            # main loop
            iters = 0
            while True:
                hset = hitman.get()
                iters += 1
#                 if self.verbose > 1:
#                     print('iter:', iters)
#                     print('cand:', hset)                    
                if hset == None:
                     break                    
                
                if oracle.solve(assumptions=[self.assums[i] for i in hset]):                   
                    to_hit = []
                    satisfied, unsatisfied = [], []

                    removed = list(set(range(len(self.assums))).difference(set(hset)))
                    # print(removed)

                    model = oracle.get_model()
                    for h in removed:
                        # assert '_' not in self.inps[self.sel2fid[self.assums[h]]]
                        # categorical data are not handled
                        if model[abs(self.assums[h]) - 1] != self.assums[h]:
                            unsatisfied.append(h)
                        else:
                            hset.append(h)
                    # print(unsatisfied, hset)
                    # computing an MCS (expensive)
                    to_hit = reduce_coxp(hset, unsatisfied)
                    #if self.verbose > 1:
                    #    print('coex:', to_hit)
                    hitman.hit(to_hit)
                    duals.append([self.sel2fid[self.assums[i]] for i in to_hit])
                    if len(duals)>=xnum:
                        break
                else:
                    #if self.verbose > 2:
                    #    print('expl:', hset)                    
                    expls.append([self.sel2fid[self.assums[i]] for i in hset])
                    #print(expls[-1])
                    hitman.block(hset)
                    if len(expls) >= xnum:
                        break                      
        
        oracle.delete()
        
        return expls  
    
    
    
    def _enumus2(self,  oracle, xnum, smallest=False):
        """
            marco-based algo for AXp's enumeration
        """
        expls = [] # AXp's
        duals = [] # CXp's
        v2fmap = {h:i for i,h in enumerate(self.assums)}
        
        if oracle is None:
            oracle = Solver(name="glucose3")
            oracle.append_formula(self.cnf)    
            
        with Hitman(bootstrap_with=[[i for i in range(len(self.assums))]]) as hitman:
            # computing unit-size MCS/MUS
            for i, hypo in enumerate(self.assums):
                to_test = self.assums[:i] + self.assums[(i + 1):]
                if oracle.solve(assumptions=to_test):
                    hitman.block([i]) # mcs
                    duals.append([self.sel2fid[hypo]])
                elif not oracle.solve(assumptions=[hypo]):
                    hitman.hit([i]) # mus
                    expls.append([self.sel2fid[hypo]])
                    yield expls[-1]
            
            # main loop
            iters = 0
            while True:
                hset = hitman.get()
                iters += 1                 
                if hset == None:
                     break 
                        
                removed = list(set(range(len(self.assums))).difference(set(hset)))
                #print(hset, removed)
                to_test = [self.assums[j] for j in removed]
                if not oracle.solve(assumptions=to_test):                 
                    core = oracle.get_core()
                    core = [h for h in core if h in to_test]

                    if len(core) > 1 : # reduce to MUS
                        for i, p in enumerate(core):
                            to_test = core[:i] + core[(i + 1):]
                            if not oracle.solve(assumptions=to_test):
                                core[i] = -p 
                        core = [p for p in core if p > 0]  
                        
                    to_hit = [v2fmap[h] for h in core]
                    
                    expls.append([self.sel2fid[self.assums[i]] for i in to_hit])
                    hitman.hit(to_hit) 
                    
                    yield expls[-1]
                    if len(expls) >= xnum:
                        break                     
                else:
                    #print(hset)
                    duals.append([self.sel2fid[self.assums[i]] for i in hset])
                    hitman.block(hset)
                    if len(duals) >= xnum:
                        break                    
        oracle.delete()
        
        #return expls                     
        
            
    def _enumcs(self, oracle, xnum, smallest=False):        
        # compute CXp's/AE's    
        if oracle is None:    
            wcnf = WCNF()
            for cl in self.cnf:
                wcnf.append(cl)    
            for p in self.assums:
                wcnf.append([p], weight=1)
            if smallest:    
                # incremental maxsat solver    
                oracle = RC2(wcnf, adapt=True, exhaust=True, minz=True)
            else:
                # mcs solver
                oracle = LBX(wcnf, use_cld=True, solver_name='g3')
                #oracle = MCSls(wcnf, use_cld=True, solver_name='g3')                
                
        if smallest:  
            # minimum cardinality
            for model in oracle.enumerate(block=-1):
                #model = [p for p in model if abs(p) in self.assums]
                expl = sorted([self.sel2fid[-p] for p in model if (p<0 and (-p in self.assums))])
#                 cxp_feats = [f'f{j}' for j in expl]
#                 advx = []
#                 for f in cxp_feats:
#                     ps = [p for p in model if (p>0 and (p in self.enc.ivars[f]))]
#                     assert(len(ps) == 1)
#                     advx.append(tuple([f,self.enc.nameVar(ps[0])]))   
#                 yield advx
                yield expl
                if xnum <= j+1:
                    break                
        else:
            # subset minimal
            for j, mcs in enumerate(oracle.enumerate()):
                expl = sorted([self.sel2fid[self.assums[i-1]] for i in mcs])
                #assumptions = [-p if(i in mcs) else p for i,p in enumerate(self.assums, 1)]
                #for k, model in enumerate(oracle.oracle.enum_models(assumptions), 1):
#                 assumptions = [-p if(i in mcs) else p for i,p in enumerate(self.assums, 1)]                
#                 assert (oracle.oracle.solve(assumptions))
#                 model = oracle.oracle.get_model()
#                 cxp_feats = [f'f{j}' for j in expl]
#                 advx = []
#                 for f in cxp_feats:
#                     ps = [p for p in model if (p>0 and (p in self.enc.ivars[f]))]
#                     assert(len(ps) == 1)
#                     advx.append(tuple([f,self.enc.nameVar(ps[0])]))
#                 yield advx
                oracle.block(mcs)
                yield expl
                if xnum <= j+1:
                    break
                
        oracle.delete()
        oracle = None
        
        
        
#
#==============================================================================
class MXExplainer(SATExplainer):
    """
        A MaxSAT-inspired minimal explanation extractor for Random Forest models.
    """

    def __init__(self, enc, inps, preamble, target_name, bounds=None, slv='g3', verb=1):
        super(MXExplainer, self).__init__(enc, inps, preamble, target_name, verb)
        self.slv_name = slv
        self.x_min, self.x_max = bounds if bounds else (None, None)
        self.ucld = True
        self.unit_mcs = True

    def _prepare_encoding(self, encoding):
        for label in range(self.enc.num_class):
            if label == self.enc.target:
                encoding[label] = ClassEnc(formula=WCNF(), leaves=self.enc.leaves[label], trees=[])
            else:
                formula = WCNF()
                for cl in self.cnf:
                    formula.append(cl)
                for cl in self.enc.soft[label].hard:
                    formula.append(cl)
                for cl,w in zip(self.enc.soft[label].soft, self.enc.soft[label].wght):
                    formula.append(cl, weight=w)
                formula.vmax =  self.enc.soft[label].vmax
                formula.cost =  self.enc.soft[label].cost
                encoding[label] = ClassEnc(formula, self.enc.leaves[label], [])        

    def _mus(self):
        """
            deletion-based linear search algo for extracting an AXp (MUS)
        """
                
        encoding = {}
        self._prepare_encoding(encoding)                

        # MaxSAT oracle
        oracle = MXReasoner(encoding, self.enc.target, solver=self.slv_name, oracle='int', am1=True,
                exhaust=True, minz=True, trim=0)       
                
        for i, p in enumerate(self.assums):
            to_test = self.assums[:i] + self.assums[(i + 1):] + [-p, -self.sel2v[p]]
            # oracle.get_coex(to_test, full_instance=[True,False],  early_stop=True)
            if not oracle.get_coex(to_test,  early_stop=True):
                self.assums[i] = -p 
        core = [p for p in self.assums if p > 0]     
        oracle.delete()
        
        return core
               
        
    def _mmus(self):
        #raise NotImplementedError('Computing smallest abductive explanations is not yet implemented.')
        return self._mus()    
    
        
    def _mcs(self):
        """
            Linear search + CLD algo for extracting a CXp (MCS)
        """
        encoding = {}
        self._prepare_encoding(encoding)  
        self.calls = 0
        
        # MaxSAT oracle
        self.slv = MXReasoner(encoding, self.enc.target, solver=self.slv_name, oracle='int', am1=True,
                exhaust=True, minz=True, trim=0)  
#         assert(self.slv.get_coex(self.assums,  early_stop=True) is None)

        def do_cld_check(fd, ss_assumps, bb_assumps, setd):
            """
                Do the "clause :math:`D`" check.
            """
            # adding a selector literal to clause D
            assert (self.slv.ortype == 'int')
            topv = max([self.slv.oracles[clid].pool.top for clid in self.slv.oracles])
            topv += 1
            sel = topv
            cld = fd+[-sel]

            # adding clause D
            # self.oracle.add_clause(cld)
            # self.ss_assumps.append(sel)
            for clid in self.slv.oracles:
                self.slv.oracles[clid].add_clause(cld) 
            
            setd = []
            st = self.slv.get_coex(ss_assumps+[sel]+bb_assumps, early_stop=True)
            
            if st: 
                for l in cld[:-1]:
                    # filtering all satisfied literals
                    if st[abs(l) - 1] > 0:
                        ss_assumps.append(l)
                    else:
                        setd.append(l)      
            else:
                # clause D is unsatisfiable => all literals are backbones
                bb_assumps.extend([-h for h in fd])

            # deactivating clause D
            for clid in self.slv.oracles:
                self.slv.oracles[clid].add_clause([-sel])
            
            return ss_assumps, bb_assumps, setd
        

        # setting preferred polarities
        for clid in self.slv.oracles:
            self.slv.oracles[clid].oracle.set_phases(self.assums) 
        
        # unit-size check
        if self.unit_mcs:
            for i,p in enumerate(self.assums):
                self.calls += 1
                if self.slv.get_coex(self.assums[:i]+self.assums[i+1:], early_stop=True):
                    return [self.sel2fid[p]]

        # over-approx
        model = self.slv.get_coex([], early_stop=True)
        assert (len(model))
        self.assums = [p if model[abs(p)-1]>0 else -p for p in self.assums]
        # self.enc.printLits(self.assums) 
        
        bb_assumps = []
        ss_assumps = [p for p in self.assums if p>0]
        setd = [-p for p in self.assums if p<0]
        
        i = 0
        while i < len(setd):
            #============================#
            if self.ucld:
                ss_assumps, bb_assumps, setd = do_cld_check(setd[i:], ss_assumps, bb_assumps, setd)
                i = 0
                self.calls += 1
            #=========================#
            if setd:
                # if may be empty after the clause D check
                ss_assumps.append(setd[i])
                st = self.slv.get_coex(ss_assumps + bb_assumps, early_stop=True)
                if not st:
                    ss_assumps.pop()
                    bb_assumps.append(-setd[i])
                else:
                    wclid = max(self.slv.scores, key=lambda k: self.slv.scores[k])
                    assert (wclid != self.slv.target)
                    st2 = [self.slv.oracles[wclid]._map_extlit(ext_lit) for ext_lit in st if ext_lit]
                    self.slv.oracles[wclid].oracle.set_phases(st2)  
                    
                self.calls += 1    
            i += 1
            
        mcs = [self.sel2fid[-p] for p in bb_assumps] 
        
#         for i, p in enumerate(self.assums):
#             if p > 0:
#                 continue
#             to_test = self.assums[:i] + self.assums[(i + 1):] + [-p, self.sel2v[-p]]
#             if self.slv.get_coex(to_test,  early_stop=True):
#                 self.assums[i] = -p
#         mcs = [self.sel2fid[-p] for p in self.assums if p < 0]
#         #oracle.delete() 
        
        return mcs
    
    
    def _mmcs(self, L_norm='l0'):
        """
            computed smallest CXp, w.r.t. L0/L1- norm distance
        """
        L_norm = 'L1'
        
        sCXp, rtimes = None, []
        lb = len(self.assums)
        
        def ortools_oracle(wcnf, pb, lb):
            def l2bv(l):
                if l > 0:
                    bv = bvars[abs(l) - 1]
                else:
                    bv = ~bvars[abs(l) - 1]
                return bv

            model = cp_model.CpModel()
            slv = cp_model.CpSolver()
            slv.parameters.max_time_in_seconds = 600.0
            
            bvars = [model.new_bool_var(name=f'x_{i + 1}') for i in range(wcnf.nv)]

            for cl in wcnf.hard:
                cl = [l2bv(l) for l in cl]
                model.add_bool_or(cl)

            model.add_linear_constraint(sum([w * l2bv(l) for l, w in zip(pb.lhs, pb.coeffs)]), pb.lb, pb.ub)
            model.add(sum([~l2bv(l) for l in self.assums]) <= lb)

            if L_norm.lower() == 'l0':
                model.minimize(sum([~l2bv(l) for l in self.assums]))
            else: # L1-norm
                model.maximize(sum([w * l2bv(cl[0]) for cl, w in zip(wcnf.soft, wcnf.wght)]))

            status = slv.solve(model)
            if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
                exp = [self.sel2fid[h] for h in self.assums if slv.value(~l2bv(h))]
            else:
                exp = None

            return exp       
        
        def pysat_oracle(wcnf, pb_cnf, lb):

            for cl in pb_cnf:
                wcnf.append(cl)

            amk = CardEnc.atmost(lits=[-l for l in self.assums], top_id=wcnf.nv + 1, bound=lb)
            for cl in amk.clauses:
                wcnf.append(cl)

            if L_norm.lower() == 'l0':
                slv = RC2(wcnf, solver='g3', adapt=False, exhaust=True, minz=False, trim=5)
            else: # L1-norm
                slv = RC2Stratified(wcnf, solver='g3', adapt=True, blo='full', exhaust=True, minz=True, trim=0)

            model = slv.compute()
            if model:
                expl = [self.sel2fid[p] for p in self.assums if (model[abs(p) - 1] < 0)]
            else:
                expl = None 
                
            return expl    
        
        for cid in range(self.enc.num_class):
            if cid == self.enc.target:
                continue
            wcnf = WCNF()
            wcnf.extend(self.cnf.clauses)
            
            # weight and the current & target class
            wght, lhs, cost = [], [], 0
            ub = 0
            for (lit, w1), (lit2, w2) in zip(self.enc.leaves[cid], self.enc.leaves[self.enc.target]):
                assert (lit == lit2)
                if (w1 - w2):
                    w = (w1 - w2) * (10 ** self.enc.relax)    ########## TO CHECK with xreason
                    cost += 0 if w > 0 else -w
                    w, l = (w, lit) if w > 0 else (-w, -lit)
                    ub += w
                    wght.append(w)
                    lhs.append(l)                   
            
            #print(len(self.enc.leaves[cid]), len(self.enc.soft[cid].soft + self.enc.soft[cid].hard))
            assert cost < ub
            
            
            if L_norm.lower() == 'l0':
                for h in self.assums:
                    wcnf.append([h], weight=1)
            elif L_norm.lower() == 'l1':
                assert ((self.x_min is not None) and (self.x_max is not None))
                for h in self.assums:
                    i = self.sel2fid[h]
                    f = f'f{i}'
                    splits = np.array([self.x_min[i]] + self.enc.intvs[f][:-1] + [self.x_max[i]])
                    splits = (splits - self.x_min[i]) / (self.x_max[i] - self.x_min[i])
                    medians = [(splits[j + 1] + x) / 2.0 for j, x in enumerate(splits[:-1])]
                    mu = medians[self.in2Iid[i]]
                    wghts = 1.0 - abs(mu - medians)
                    wghts = np.round(wghts, self.enc.relax)
                    #if len(wghts) == 2:
                    #    print("medians", medians)
                    #    print("splits", splits)
                    #    print(self.in2Iid[i], mu)
                    for l, w in zip(self.enc.ivars[f], wghts):
                        wcnf.append([l], weight=w)                
            else:
                raise NotImplementedError(f"{L_norm} norm distance not implelemented.")
            
            rtime = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                     resource.getrusage(resource.RUSAGE_SELF).ru_utime
            
            if self.slv_name == 'ortools':
                pb_lin = SimpleNamespace(lhs=lhs, coeffs=wght, lb=cost, ub=ub)
                expl = ortools_oracle(wcnf, pb_lin, lb)
            else:
                # self.optns.solver == 'g3':
#                 wcnf.extend(self.enc.soft[cid].hard)
#                 lhs = [cl[0] for cl in self.enc.soft[cid].soft]
#                 wght = [w * (10 ** self.enc.relax) for w in  self.enc.soft[cid].wght]
#                 print(set([w for w in wght]))
#                 cost = (self.enc.soft[cid].vmax - self.enc.soft[cid].cost) * (10 ** self.enc.relax)
                
                pb_cnf = PBEnc.atleast(lits=lhs, weights=wght, bound=cost, vpool=self.enc.vpool, encoding=3)
                expl = pysat_oracle(wcnf, pb_cnf, lb)

            rtime = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                     resource.getrusage(resource.RUSAGE_SELF).ru_utime - rtime           
            rtimes.append(rtime)

            #print(expl, rtime, lb)

            if expl and (sCXp is None or len(expl) < len(sCXp)):
                sCXp = expl
                lb = len(expl) - 1

                if len(expl) == 1:
                    break
                    
        return sCXp
    
        
    
    def enumerate(self, sample, xtype='con', smallest=False, xnum=100):
        """
            Enumerate subset- and cardinality-minimal explanations.
        """
        time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime
        
        if 'assums' not in dir(self):
            self.prepare_selectors(sample)
            self.assums = sorted(set(self.assums))
            
        encoding = {}
        self._prepare_encoding(encoding)  
        
        # MaxSAT oracle
        oracle = MXReasoner(encoding, self.enc.target, solver='g3', oracle='int', am1=True,
                exhaust=True, minz=True, trim=0)
        
        if xtype == 'abd':
            axps, cxps = self._enumus(oracle, xnum, smallest)
        else:
            # xtype == 'con'
            cxps, axps = self._enumcs(oracle, xnum, smallest) 
            
        time = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + \
                resource.getrusage(resource.RUSAGE_SELF).ru_utime - time 
        if self.verbose:
            print('c expl time: {0:.3f}'.format(time))
            
        oracle.delete()  
        return axps, cxps
    
            
    def _enumus(self, oracle, xnum, smallest=False):        
        # result
        axps = []
        # just in case, let's save dual (contrastive) explanations
        cxps = []

        with Hitman(bootstrap_with=[[i for i in range(len(self.assums))]], htype='sorted' if smallest else 'lbx') as hitman:
            # computing unit-size MCSes
            for i,p in enumerate(self.assums):
                to_test = self.assums[:i] + self.assums[(i + 1):]    
                if oracle.get_coex(to_test, early_stop=True):
                    hitman.hit([i])
                    cxps.append([self.sel2fid[p]])
            
            # main loop
            iters = 0
            while True:
                hset = hitman.get()
                iters += 1

                if self.verbose > 2:
                    print('iter:', iters)
                    print('cand:', hset)

                if hset == None:
                    break

                # self.calls += 1
                #print(hset, [self.assums[i] for i in hset])
                coex = oracle.get_coex([self.assums[i] for i in hset], early_stop=True)
                if coex:
                    to_hit = []
                    satisfied, unsatisfied = [], []
                    
                    removed = list(set(range(len(self.assums))).difference(set(hset)))
                    for j in removed:
                        if coex[abs(self.assums[j]) - 1] != self.assums[j]:
                            unsatisfied.append(j)
                        else:
                            hset.append(j)

                    unsatisfied = list(set(unsatisfied))
                    hset = list(set(hset))

                    # computing an MCS (expensive)
                    for j in unsatisfied:
                        # self.calls += 1
                        to_test = [self.assums[i] for i in hset]+[self.assums[j]]
                        if oracle.get_coex(to_test, early_stop=True):
                            hset.append(j)
                        else:
                            to_hit.append(j)

                    if self.verbose > 2:
                        print('coex:', to_hit)

                    hitman.hit(to_hit)

                    cxps.append([self.sel2fid[self.assums[i]] for i in to_hit])
                else:
                    if self.verbose > 2:
                        print('expl:', hset)

                    axps.append([self.sel2fid[self.assums[i]] for i in hset])
                    hitman.block(hset)
                    if len(axps) >= xnum:
                        break
                    
        return axps, cxps  
    
    
    def _enumcs(self, oracle, xnum, smallest=False):        
        # result
        cxps = []
        # just in case, let's save dual (abductive) explanations
        duals = [] 
        
        with Hitman(bootstrap_with=[[i for i in range(len(self.assums))]], htype='sorted' if smallest else 'lbx') as hitman:
            # computing unit-size MUSes
            for i, h in enumerate(self.assums):
                to_test = self.assums[:i] + self.assums[(i + 1):]
                if not oracle.get_coex([h], early_stop=True):
                    hitman.hit([i])
                    duals.append([self.sel2fid[h]])                    
                elif oracle.get_coex(to_test, early_stop=True):
                    hitman.block([i])
                    cxps.append([self.sel2fid[h]]) 
                    
            v2fmap = {p:i for i,p in enumerate(self.assums)}
            
            # main loop
            iters = 0
            while True:
                hset = hitman.get()
                iters += 1

                if self.verbose > 2:
                    print('iter:', iters)
                    print('cand:', hset)

                if hset == None:
                    break

                # self.calls += 1
                
                removed = list(set(range(len(self.assums))).difference(set(hset)))
                to_test = [self.assums[j] for j in removed]
                if not oracle.get_coex(to_test, early_stop=True):
                    to_hit = oracle.get_reason()
                    #print(to_hit)

                    if len(to_hit) > 1 : # reduce to MUS
                        to_hit = list(to_hit)
                        for i, p in enumerate(to_hit):
                            to_test = to_hit[:i] + to_hit[(i + 1):]
                            if not oracle.get_coex(to_test,  early_stop=True):
                                to_hit[i] = -p 
                        to_hit = [p for p in to_hit if p > 0]  
                        
                    to_hit = [v2fmap[h] for h in to_hit]
                    
                    duals.append([self.sel2fid[self.assums[i]] for i in to_hit])

                    if self.verbose > 2:
                        print('coex:', to_hit)

                    hitman.hit(to_hit)
                else:
                    if self.verbose > 2:
                        print('expl:', hset)

                    cxps.append([self.sel2fid[self.assums[i]] for i in hset])
                    # print(cxps[-1])
                    hitman.block(hset)
                    
                    if len(cxps) >= xnum:
                        break

        return cxps, duals
