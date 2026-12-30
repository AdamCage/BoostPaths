// Narrow in-process interface to the probability forest in diversityForest 0.6.0.
// The original sources are fetched and compiled separately. Only this adapter
// belongs to BoostPaths. Input is column-major, double, finite, class ids 1/2.
#include "DataDouble.h"
#include "ForestProbability.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <string>
#include <memory>
#include <stdexcept>
using namespace diversityForest;
using std::vector;
using Matrix = std::unique_ptr<DataDouble>;
using Labels = std::vector<std::string>;

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

static Matrix matrix(const double* x,size_t n,size_t width) {
    Labels names{"y"};
    for (size_t j=1; j<width; ++j) names.push_back("x"+std::to_string(j));
    auto m=std::make_unique<DataDouble>(vector<double>(x,x+n*width),names,n,width);
    m->setIsOrderedVariable(Labels{});
    return m;
}

class Interaction : public ForestProbability {
public:
    size_t width;
    void init(Matrix x,size_t p,unsigned count,unsigned min_node,unsigned npairs_,
              unsigned depth,unsigned seed_,bool prediction) {
        width=p+1;
        vector<vector<double>> weights;
        vector<vector<size_t>> bag,pairs;
        // interactionfor uses every pair when choose(p,2) <= 5000.
        for(size_t i=0;i<p;i++) for(size_t j=i+1;j<p;j++) pairs.push_back({i,j});
        vector<double> frac{1.}, cw;
        unsigned eim=0,mode=2;
        initR("y",std::move(x),0,count,nullptr,seed_,1,IMP_NONE,min_node,weights,{},"",
              prediction,true,{},false,DEFAULT_SPLITRULE,cw,bag,false,false,frac,30,npairs_,
              1.,.5,.1,false,RESPONSE,1,false,depth,pairs,eim,mode);
    }
    size_t positive() const {
        auto &values=getClassValues();
        auto it=std::find(values.begin(),values.end(),2.);
        if(it==values.end() || values.size()!=2) throw std::runtime_error("classes");
        return it-values.begin();
    }
    void average(const DataDouble& data,size_t count,double* out) {
        if(count==0||count>trees.size()) throw std::runtime_error("tree count");
        size_t col=positive();
        std::fill(out,out+data.getNumRows(),0.);
        for (size_t j=0;j<count;++j) {
            auto& t=dynamic_cast<TreeProbability&>(*trees[j]);
            t.predictMultivariate(&data,false);
            for(size_t i=0;i<data.getNumRows();i++) out[i]+=t.getPrediction(i).at(col);
        }
        for(size_t i=0;i<data.getNumRows();i++) out[i]/=count;
    }
    // A second, slower route used only for regression tests.
    void reload(Matrix data,unsigned count,double* out) {
        auto children=getChildNodeIDs();
        auto ids=getSplitVarIDs();
        auto cut=getSplitValues();
        auto ty=getSplitTypes();
        auto mid=getSplitMultVarIDs();
        auto dir=getSplitDirects();
        auto vals=getSplitMultValues();
        auto mc=getChildMuwNodeIDs();
        auto mv=getSplitMuwValues();
        auto classes=getClassValues();
        auto leaves=getTerminalClassCounts();
        auto ordered=getIsOrderedVariable();
        Interaction f;
        f.init(std::move(data),width-1,count,5,0,0,1,true);
        f.loadForest(getDependentVarId(),count,children,ids,cut,ty,mid,dir,vals,mc,mv,classes,leaves,ordered);
        f.run(false,false);
        const auto& probs=f.getPredictions().at(0);
        const auto col=positive();
        for(size_t i=0;i<probs.size();++i) out[i]=probs[i].at(col);
    }
};

EXPORT void* bp_fit(const double* x,size_t n,size_t p,unsigned trees,unsigned minimum,
                    unsigned pairs,unsigned depth,unsigned seed) {
    try {
        auto f=std::make_unique<Interaction>();
        f->init(matrix(x,n,p+1),p,trees,minimum,pairs,depth,seed,false);
        f->run(false,false);
        f->positive();
        return f.release();
    } catch(...) {return nullptr;}
}

EXPORT int bp_predict(Interaction* f,const double* x,size_t n,unsigned count,int check,double* out) {
    try {
        auto d=matrix(x,n,f->width);
        if(check) f->reload(std::move(d),count,out);
        else f->average(*d,count,out);
        return 0;
    } catch(...) {return 1;}
}

EXPORT void bp_delete(Interaction* f) {delete f;}
