"""Monthly settlement for the standalone heat-pump scenarios."""

import numpy as np


def bill_heat_pump(flows,geo,s,used=None):
    count=flows['grid'].shape[0]
    used=np.zeros(count) if used is None else np.asarray(used)
    # A keret az A-mérő összes vételezésére vonatkozik: hálózat + megosztás.
    grid=flows['grid'].sum(axis=1)*s.dt;share=flows['shared'].sum(axis=1)*s.dt
    total=grid+share; low=np.minimum(total,np.maximum(s.annual_cap-used,0));high=total-low
    # A havi elszámolás egységes átlagárat ad hálózati és megosztott energiára.
    fraction=np.divide(low,total,out=np.zeros_like(low),where=total>1e-12)
    cost=grid*(fraction*s.low+(1-fraction)*s.high)
    cost+=share*(fraction*s.shared_low+(1-fraction)*s.shared_high+s.shared_rhd)
    # Közösségi belső eladás átadás: a vevőnél költség, az eladónál bevétel.
    cost+=(geo.sum(axis=1)*s.geo-flows['export'].sum(axis=1)*s.export
           -flows['sold'].sum(axis=1)*s.export)*s.dt
    return cost,used+total
