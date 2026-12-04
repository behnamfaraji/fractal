import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def style(ax):
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))

def bands(ax, config):
    ax.axhspan(config.lower,config.upper,color='gray',alpha=.10)
    for y in [config.lower,.5,config.upper]: ax.axhline(y,ls='--',lw=.8,color='gray')

def create_charts(prices, analyses, config, folder, label):
    paths=[]
    def save(fig,name):
        p=folder/(name+'.png'); fig.tight_layout(); fig.savefig(p,dpi=160,bbox_inches='tight'); plt.close(fig); paths.append(p)
    fig,ax=plt.subplots(figsize=(10,3.4)); ax.plot(prices.index,prices); ax.set_title(label+' | Adjusted price'); style(ax); save(fig,'price')
    fig,ax=plt.subplots(figsize=(10,4.4))
    for w,df in analyses.items():
        ax.plot(df.index,df.H,label=f'{w} sessions',lw=1.8)
    bands(ax,config); style(ax); ax.legend(ncol=4,loc='best'); ax.set_title('Multi-scale rolling Hurst'); ax.set_ylabel('H'); save(fig,'hurst_comparison')
    for w,df in analyses.items():
        fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
        for ax,col in zip(axes,['H','Velocity','Acceleration']):
            ax.plot(df.index,df[col],lw=1.7); ax.set_ylabel(col); style(ax)
            if col=='H': bands(ax,config)
            else: ax.axhline(0,color='gray',ls='--',lw=.8)
        fig.suptitle(f'{w}-session window | Hurst dynamics'); save(fig,f'dynamics_{w}')
    return paths
