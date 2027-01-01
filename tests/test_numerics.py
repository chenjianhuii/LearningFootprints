import unittest
import numpy as np
from learning_footprints.predictors import ProfileRidge, Scores, score
from learning_footprints.decomposition import ReferenceSpace,compute_alpha,fit_units,explained_variance,match_axes
from learning_footprints.panels import problem_key,_partition
from learning_footprints.common import assert_disjoint
from learning_footprints.analysis import balanced_bank,chunk_scores


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.matrix=self.rng.laplace(size=(240,8))@self.rng.normal(size=(8,96))
        self.bank=np.arange(60)
        self.train=np.arange(60,180)
        self.test=np.arange(180,240)
        self.obs=np.arange(24)
        self.targets=np.arange(24,96)

    def test_ridge_equation_and_centering(self):
        x=self.matrix[np.ix_(self.bank,self.obs)]
        q=self.matrix[np.ix_(self.test,self.obs)]
        fit=ProfileRidge.fit(x)
        z=(x-x.mean(0))/fit.scales
        expected=np.linalg.solve(z@z.T+fit.penalty*np.eye(len(z)),z@((q-fit.mean)/fit.scales).T).T
        np.testing.assert_allclose(fit.encode(q),expected,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(fit.encode(fit.mean[None,:]),0,atol=1e-12)

    def test_chunk_scores_equal_dense(self):
        fit=ProfileRidge.fit(self.matrix[np.ix_(self.bank,self.obs)])
        pred=fit.decode(fit.encode(self.matrix[np.ix_(self.test,self.obs)]),self.matrix[np.ix_(self.bank,self.targets)])
        dense=score(self.matrix[np.ix_(self.test,self.targets)],pred)
        chunk=chunk_scores(self.matrix,self.bank,self.test,self.obs,self.targets,7,9)
        for key in dense:
            self.assertAlmostEqual(dense[key],chunk[key])

    def test_decomposition_span_and_extension(self):
        sp=ReferenceSpace.build(self.matrix,self.bank,self.targets)
        alpha=compute_alpha(self.matrix,self.bank,self.obs,self.train)
        units=fit_units(sp,alpha,8,"ica",42)
        np.testing.assert_allclose(units.coefficients.sum(0),0,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(units.axes,axis=0),1,atol=1e-9)
        mu,h=units.extend(self.matrix,self.targets)
        np.testing.assert_allclose(mu,units.mean)
        np.testing.assert_allclose(h,units.axes)
        ev=explained_variance(self.matrix,self.test,self.targets,units)
        self.assertGreater(ev["explained_variance"],.999)
        i,j,cos,corr=match_axes(units,units,self.matrix[np.ix_(self.test,self.targets)])
        np.testing.assert_allclose(cos,1,atol=1e-9)
        np.testing.assert_allclose(corr,1,atol=1e-9)

    def test_rotations_preserve_rank_span(self):
        sp=ReferenceSpace.build(self.matrix,self.bank,self.targets)
        alpha=compute_alpha(self.matrix,self.bank,self.obs,self.train)
        values=[]
        for method in ["pca","ica","varimax"]:
            u=fit_units(sp,alpha,4,method)
            values.append(explained_variance(self.matrix,self.test,self.targets,u)["explained_variance"])
        np.testing.assert_allclose(values,values[0],rtol=1e-9,atol=1e-9)

    def test_problem_split(self):
        self.assertEqual(problem_key("A\u3000B"),problem_key("ab"))
        records=[dict(problem_id=str(i//3)) for i in range(60)]
        groups=_partition(records,[.5,.25,.25],12)
        assert_disjoint(**{str(i):[r["problem_id"] for r in g] for i,g in enumerate(groups)})
        self.assertEqual(sum(map(len,groups)),len(records))

    def test_balanced_bank(self):
        rows=[dict(domain=d,problem_id=str(i//3)+d) for d in ("a","b","c") for i in range(18)]
        bank=balanced_bank({"sources":rows},np.arange(len(rows)),18,42)
        self.assertEqual(len(set(bank)),18)
        self.assertEqual([rows[i]["domain"] for i in bank[:3]],["a","b","c"])
        self.assertEqual(sum(rows[i]["domain"]=="a" for i in bank),6)


if __name__=="__main__":unittest.main()
