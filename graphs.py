import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
import geopandas as gpd
import warnings
warnings.filterwarnings('ignore')


data_ = 'asg2.1/owid-co2-data.csv'
map = 'ne_110m_admin_0_country.shp'

df = pd.read_csv(data_)
df['iso_code'] = df['iso_code'].fillna('')
country = df[(df['iso_code'] != '') & ~df['iso_code'].str.startswith('OWID')]

# 2022 data for maps
map_df = (country[country['year'] == 2022]
          [['country', 'iso_code', 'co2_per_capita']]
          .dropna().copy())
world_mean = map_df['co2_per_capita'].mean()
map_df['deviation'] = map_df['co2_per_capita'] - world_mean

# top 30 by mean co2_per_capita from 2000-2022
pivot = (country[country['year'].between(2000, 2022)]
         .pivot_table(index='country', columns='year', values='co2_per_capita')
         .dropna(thresh=20).ffill(axis=1).bfill(axis=1))
top30     = pivot.loc[pivot.mean(axis=1).nlargest(30).index].sort_index()
log_top30 = np.log1p(top30)

real_ticks = [0.5, 1, 2, 5, 10, 20, 40]
log_ticks  = [np.log1p(v) for v in real_ticks]

# world geometry GenAI used to fic this issue
world   = gpd.read_file(map)
iso_col = next(c for c in world.columns if c.upper() in ('ISO_A3', 'ISO_A3_EH', 'ADM0_A3'))
geo     = world.merge(map_df, left_on=iso_col, right_on='iso_code', how='left')

#  MAP 1: sequential
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_facecolor('#d6eaf8')

norm = Normalize(0, map_df['co2_per_capita'].quantile(0.97))
geo[geo['co2_per_capita'].notna()].plot(column='co2_per_capita', ax=ax,
    cmap='YlOrRd', norm=norm, linewidth=0.3, edgecolor='white')
geo[geo['co2_per_capita'].isna()].plot(ax=ax,
    color='lightgrey', linewidth=0.3, edgecolor='white')

cbar = fig.colorbar(ScalarMappable(norm=norm, cmap='YlOrRd'), ax=ax, shrink=0.6)
cbar.set_label('CO2 per capita (t/person)')
cbar.ax.axhline(norm(world_mean), color='navy', lw=1.5, ls='--')
cbar.ax.text(1.3, norm(world_mean), f'world mean\n{world_mean:.1f}t',
             va='center', fontsize=8, color='navy')

ax.set(xlim=(-180,180), ylim=(-60,85), xticks=[], yticks=[])
ax.set_title('CO2 per Capita by Country (2022) — Sequential', fontsize=13)
ax.legend(handles=[mpatches.Patch(color='lightgrey', label='No data')], loc='lower left')
plt.tight_layout()
plt.savefig('map1_sequential.png', dpi=150, bbox_inches='tight')
plt.close()
print("saved map1_sequential.png")

#  MAP 2: diverging 
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_facecolor('#d6eaf8')

vabs     = map_df['deviation'].abs().quantile(0.95)
norm_div = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
geo[geo['deviation'].notna()].plot(column='deviation', ax=ax,
    cmap='RdBu_r', norm=norm_div, linewidth=0.3, edgecolor='white')
geo[geo['deviation'].isna()].plot(ax=ax,
    color='lightgrey', linewidth=0.3, edgecolor='white')

cbar2 = fig.colorbar(ScalarMappable(norm=norm_div, cmap='RdBu_r'), ax=ax, shrink=0.6)
cbar2.set_label('Deviation from world mean (t/person)')
cbar2.ax.axhline(norm_div(0), color='black', lw=1.2)
cbar2.ax.text(1.3, norm_div(0), f'mean ({world_mean:.1f}t)', va='center', fontsize=8)

ax.set(xlim=(-180,180), ylim=(-60,85), xticks=[], yticks=[])
ax.set_title('CO2 per Capita vs World Mean (2022) — Diverging\nRed = above average | Blue = below average',
             fontsize=13)
ax.legend(handles=[mpatches.Patch(color='lightgrey', label='No data')], loc='lower left')
plt.tight_layout()
plt.savefig('map2_diverging.png', dpi=150, bbox_inches='tight')
plt.close()
print("saved map2_diverging.png")

#HEATMAP: alphabetically
fig, ax = plt.subplots(figsize=(15, 10))
sns.heatmap(log_top30, ax=ax, cmap='YlOrRd',
            linewidths=0.3, linecolor='white',
            cbar_kws={'shrink': 0.5})
cbar3 = ax.collections[0].colorbar
cbar3.set_ticks(log_ticks)
cbar3.set_ticklabels(real_ticks)
cbar3.ax.set_ylabel('CO2 per capita t/yr (log scale)')
ax.set_title('CO2 per Capita — Top 30 country (2000-2022) — Alphabetical', fontsize=13)
ax.set_xlabel('Year'); ax.set_ylabel('')
ax.tick_params(axis='x', labelsize=8, rotation=45)
ax.tick_params(axis='y', labelsize=9, rotation=0)
plt.tight_layout()
plt.savefig('task2_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("saved task2_heatmap.png")

# CLUSTERMAP: clustered rowsand time order  in columns
g = sns.clustermap(log_top30,
                   row_cluster=True, col_cluster=False,
                   method='ward', metric='euclidean',
                   cmap='YlOrRd', linewidths=0.25, linecolor='white',
                   figsize=(16, 11), cbar_pos=(1.02, 0.3, 0.02, 0.35),
                   dendrogram_ratio=(0.15, 0))
cbar4 = g.ax_heatmap.collections[0].colorbar
cbar4.set_ticks(log_ticks)
cbar4.set_ticklabels(real_ticks)
cbar4.ax.set_ylabel('CO2 per capita t/yr (log scale)')
g.ax_heatmap.set_title(
    'CO2 per Capita — Top 30 country (2000-2022) — Clustered by Similarity',
    fontsize=12, pad=10)
g.ax_heatmap.set_xlabel('Year'); g.ax_heatmap.set_ylabel('')
g.ax_heatmap.tick_params(axis='x', labelsize=8, rotation=45)
g.ax_heatmap.tick_params(axis='y', labelsize=9, rotation=0)
plt.savefig('task2_clustermap.png', dpi=150, bbox_inches='tight')
plt.close()
