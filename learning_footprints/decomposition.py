"""Reference-span decomposition, extended probe profiles, and matched axes."""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import warnings
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA, MiniBatchDictionaryLearning
from sklearn.exceptions import ConvergenceWarning
from .predictors import ProfileRidge, Scores


def cells(matrix, rows, columns):
    return np.asarray(matrix[np.ix_(np.asarray(rows,dtype=int),np.asarray(columns,dtype=int))],dtype=np.float64)


def pca(centered, rank):
    if rank>min(centered.shape):
        raise ValueError("Rank exceeds the available reference span")
    cov=centered.T@centered/len(centered)
    w,v=eigh(cov,subset_by_index=[len(cov)-rank,len(cov)-1])
    return w[::-1],v[:,::-1]


def varimax(loadings, iterations=200, tol=1e-7):
    k=loadings.shape[1]; rotation=np.eye(k); old=0.
    for _ in range(iterations):
        y=loadings@rotation
        u,s,v=np.linalg.svd(loadings.T@(y**3-y@np.diag(np.sum(y**2,axis=0))/len(y)),full_matrices=False)
        rotation=u@v
        value=s.sum()
        if old and value-old<=tol*old:
            break
        old=value
    return rotation


@dataclass
class ReferenceSpace:
    """An orthonormal coordinate system spanning centered reference responses."""
    rows: np.ndarray
    columns: np.ndarray
    reference: np.ndarray
    mean: np.ndarray
    vectors: np.ndarray
    singular: np.ndarray
    basis: np.ndarray

    @classmethod
    def build(cls,matrix,bank,targets):
        reference=cells(matrix,bank,targets)
        mean=reference.mean(0)
        centered=reference-mean
        w,u=eigh(centered@centered.T)
        keep=w>max(float(w[-1])*1e-12,1e-30)
        singular=np.sqrt(w[keep]); vectors=u[:,keep]
        basis=(centered.T@vectors)/singular
        return cls(np.asarray(bank),np.asarray(targets),reference,mean,vectors,singular,basis)

    def coordinates(self,alpha):
        return (alpha@self.vectors)*self.singular

    def weights(self,coordinates):
        # H = B C, with sum(C)=0. The mean of reference rows cancels.
        c=(self.vectors/self.singular)@coordinates
        return c-c.mean(0)


@dataclass
class Units:
    mean_weights: np.ndarray
    coefficients: np.ndarray
    mean: np.ndarray
    axes: np.ndarray
    reference_ids: np.ndarray
    targets: np.ndarray
    converged: bool=True
    sparse: object=None

    @cached_property
    def dual(self):
        return np.linalg.solve(self.axes.T@self.axes,self.axes.T).T

    def encode(self,x):
        return coefficients(self,x)

    def extend(self,matrix,columns):
        b=cells(matrix,self.reference_ids,columns)
        return self.mean_weights@b,b.T@self.coefficients

    def save(self,path):
        np.savez(path,mean_weights=self.mean_weights,coefficients=self.coefficients,
                 mean=self.mean,axes=self.axes,reference_ids=self.reference_ids,
                 targets=self.targets,converged=self.converged)

    @classmethod
    def load(cls,path):
        with np.load(path) as z:
            return cls(**{k:z[k] for k in ("mean_weights","coefficients","mean","axes","reference_ids","targets","converged")})


def compute_alpha(matrix,bank,observed,rows,*,centered=True,chunk=512):
    ridge=ProfileRidge.fit(cells(matrix,bank,observed),center_before_rms=centered)
    return np.concatenate([ridge.encode(cells(matrix,rows[i:i+chunk],observed))
                           for i in range(0,len(rows),chunk)])


def fit_units(space,alpha,rank,method="ica",seed=42,opts=None):
    """Fit on predicted footprints in the reference span, not true discovery targets."""
    x=space.coordinates(alpha)
    mu=x.mean(0)
    centered=x-mu
    w,p=pca(centered,rank)
    if np.min(w)<=0:
        raise ValueError("Nonpositive eigenvalue at the requested rank")
    converged=True
    sparse=None
    if method=="pca":
        axes=p
    elif method=="ica":
        white=(centered@p)/np.sqrt(w)
        ica=FastICA(whiten=False,random_state=seed,max_iter=600,tol=5e-4)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always",ConvergenceWarning)
            ica.fit(white)
        axes=(p*np.sqrt(w))@ica.mixing_
        converged=not any(isinstance(a.message,ConvergenceWarning) for a in seen)
    elif method=="varimax":
        # Rotate PCA loadings in the original probe space.
        scaled=p*np.sqrt(w)
        axes=scaled@varimax(space.basis@scaled)
    elif method=="sparse":
        settings=opts or {}
        sparse=MiniBatchDictionaryLearning(n_components=rank,alpha=settings.get("sparse_alpha",.05),
                max_iter=settings.get("sparse_iterations",300),batch_size=512,random_state=seed,
                transform_algorithm="lasso_cd",transform_alpha=settings.get("sparse_alpha",.05))
        sparse.fit(centered@p)
        axes=p@sparse.components_.T
        # Sparse transforms need matching coefficient scaling; normalize columns
        # and use the fitted projection on the original probe space for evaluation.
        sparse.projection=space.basis@p
    else:
        raise ValueError(method)
    scales=np.linalg.norm(axes,axis=0)
    if np.any(scales==0):
        raise ValueError("Degenerate axis")
    axes=axes/scales
    mw=np.ones(len(space.rows))/len(space.rows)+alpha.mean(0)-alpha.mean()
    c=space.weights(axes)
    h=space.reference.T@c
    if sparse is not None:
        sparse.axis_scales=scales
    return Units(mw,c,mw@space.reference,h,space.rows,space.columns,converged,sparse)


def coefficients(units,x):
    if units.sparse is not None:
        return units.sparse.transform((x-units.mean)@units.sparse.projection)*units.sparse.axis_scales
    return (x-units.mean)@units.dual


def match_axes(a,b,validation):
    similarities=a.axes.T@b.axes
    i,j=linear_sum_assignment(-np.abs(similarities))
    s=np.where(similarities[i,j]<0,-1.,1.)
    left=coefficients(a,validation)[:,i]; right=coefficients(b,validation)[:,j]*s
    left-=left.mean(0);right-=right.mean(0)
    corr=(left*right).sum(0)/np.maximum(1e-30,np.linalg.norm(left,axis=0)*np.linalg.norm(right,axis=0))
    return i,j,np.abs(similarities[i,j]),corr


def explained_variance(matrix, rows, targets, units, prediction_weights=None, chunk=256):
    """Score against measured held-out footprints including all residual energy."""
    scores=Scores(len(rows)); mean=np.zeros(len(targets)); sq=0.; active=0.; n=0
    dual=units.dual
    ref=cells(matrix,units.reference_ids,targets) if prediction_weights is not None else None
    for off in range(0,len(rows),chunk):
        ids=rows[off:off+chunk]; truth=cells(matrix,ids,targets)
        if prediction_weights is None:
            x=truth
        else:
            alpha=prediction_weights[off:off+len(ids)]
            x=ProfileRidge.decode(alpha,ref)
        a=(x-units.mean)@dual if units.sparse is None else coefficients(units,x)
        pred=units.mean+a@units.axes.T
        scores.add(truth,pred,slice(off,off+len(ids)))
        mean+=truth.sum(0);sq+=np.square(truth).sum();n+=len(ids)
        active+=(np.abs(a)>.01*np.max(np.abs(a),axis=1,keepdims=True)).sum()
    denominator=sq-np.square(mean).sum()/n
    return dict(**scores.summary(),explained_variance=1-scores.error.sum()/denominator if denominator>0 else 0.,
                active_fraction_1pct=active/(len(rows)*units.axes.shape[1]))
