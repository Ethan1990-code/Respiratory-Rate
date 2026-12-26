if db=='eicu':
 x,names,omitted=q.design(complete,True)
 mm=[]
 for drop in [False,True]:
  use=[i for i,f in enumerate(names) if not drop or f!='admission_severity']
  nms=[names[i] for i in use]
  info,beta,cov=old['fit'](complete,x[:,use],nms,db,'M4_without_APS' if drop else 'M4')
  assert info['qualified_for_bounded_interpretation']
  mm.append(info)
 save('APS',mm);say('APS done')
exec((Z/'observation.py').read_text('utf-8-sig'))
save('reference',rr)
say('primary replicated', proc.height)
