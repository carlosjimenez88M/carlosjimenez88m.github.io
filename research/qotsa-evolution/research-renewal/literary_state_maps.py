from pathlib import Path
import json, hashlib
root=Path('research/qotsa-evolution/research-renewal')
prepared=Path('.research-cache/qotsa-evolution/prepared-songs.json')
songs={s['song_id']:s for s in json.loads(prepared.read_text())}
def refs(song, *nums): return [f'{song}L{i:03d}' for i in nums]
def node(i,label,mode,song,nums,actor=None,target=None):
 return {'id':i,'label_es':label,'status':mode,'source_ids':refs(song,*nums),'actor_es':actor,'target_es':target}
def edge(a,b,typ,label):return {'from':a,'to':b,'type':typ,'label_es':label}
def case(sid,nodes,edges,residue,limit):
 s=songs[sid]
 return {'song_id':sid,'title':s['title'],'year':s['year'],'album_id':s['album_id'],'source_url':s['source_url'],'lyrics_sha256':s['lyrics_sha256'],'nodes':nodes,'edges':edges,'residue_es':residue,'limit_es':limit}
cases=[]
s='Q2007T03'
cases.append(case(s,[
 node('D1','Yo convertido en mercancía','declared',s,[10,11,19,20],'yo'),
 node('D2','No repetirse otra vez','projected',s,[46],'yo'),
 node('D3','La suficiencia sigue fuera de alcance','evaluated',s,[47]),
 node('D4','Vuelve la misma declaración','formally_repeated',s,[48],'yo'),
 node('D5','La falsificación del yo vuelve al estribillo','formally_repeated',s,[55,56,57,58],'yo')
],[edge('D1','D2','declared','Se anuncia una salida de la repetición'),edge('D2','D4','repeated','La frase retorna dos líneas después'),edge('D3','D4','juxtaposed','La insuficiencia queda entre ambas apariciones'),edge('D4','D5','repeated','La autorrepresentación mercantil reaparece')],
 'El texto formula la salida y realiza una repetición de esa fórmula.',
 'La coincidencia verbal es comprobable; el sentido de repetirse podría ser estilístico o vital. No prueba una intención autoral ni una incapacidad psicológica.'))
s='Q2023T05'
cases.append(case(s,[
 node('P1','Ascenso condicionado a obediencia','imperative',s,[1,2,3,4,5,6,7],'voz que instruye','tú'),
 node('P2','¿Compensa lo recibido lo entregado?','evaluated',s,[11,12]),
 node('P3','Peso de las cadenas advertido al cortarse','represented',s,[25,26],'yo'),
 node('P3b','Yo definido por el tú y por lo adorado','declared',s,[28,29,30],'yo','tú'),
 node('P4','Pensar antes de entregar los mejores años','imperative',s,[32,33,34,35,36],'voz que instruye','tú'),
 node('P5','Seguir al otro se rechaza como posibilidad','conditional',s,[45,48],'yo','tú')
],[edge('P1','P2','evaluative','La recompensa queda sometida a una pregunta'),edge('P2','P3','declared','Una primera persona afirma una ruptura figurada'),edge('P3','P3b','juxtaposed','La ruptura no cierra la relación del yo con el tú y lo adorado'),edge('P3b','P4','enunciative_shift','De la identidad relacional al consejo al tú'),edge('P4','P5','conditional','El cierre formula la alternativa rechazada')],
 'La ruptura figurada convive con la definición del yo por el tú y con la pregunta por lo adorado.',
 'No se funden automáticamente tú, nosotros y yo. La cronología de publicación no convierte las dos canciones en vida de un personaje.'))
s='Q2005T06'
cases.append(case(s,[
 node('H1','Ausencia del destinatario','declared',s,[6],'yo','tú ausente'),
 node('H2','Reproducir y amplificar una canción compartida','represented',s,[5,6],'yo','grabación'),
 node('H3','La presencia mental exige seguir escuchando','declared',s,[7,8],'yo','huella del tú'),
 node('H4','La necesidad se reitera al cierre','formally_repeated',s,[31,32,33,34,36,37,38],'yo')
],[edge('H1','H2','represented','Una práctica responde a la ausencia'),edge('H2','H3','evaluative','La práctica se presenta como recurso necesario'),edge('H3','H4','repeated','El recurso no desemboca en regreso representado')],
 'La escucha sostiene presencia mental; el cierre no representa un regreso.',
 'El abrazo de L012 ofrece un contacto figurado o momentáneo que no debe borrarse; los estribillos sitúan otra vez la ausencia. No se mide alivio.'))
s='Q2007T09'
cases.append(case(s,[
 node('S1','Reparar el futuro','projected',s,[1],'yo'),
 node('S2','Una carga se declara quemada y enterrada','represented',s,[5]),
 node('S3','Enterrar una fotografía','imperative',s,[16,17]),
 node('S4','El amor se entrega a lo que lo deshace','declared',s,[29,30],'yo'),
 node('S5','El proyecto de reparación vuelve','formally_repeated',s,[31,33,34,35,36])
],[edge('S1','S2','juxtaposed','Proyecto futuro y acto figurado pasado no son el mismo objeto'),edge('S2','S3','imperative','La fotografía recibe una instrucción, no un resultado'),edge('S3','S4','juxtaposed','La entrega destructiva sigue formulada'),edge('S4','S5','repeated','La reparación se sostiene como proyecto')],
 'La carga enterrada no garantiza la ejecución de la orden sobre la foto ni la interrupción del vínculo destructivo.',
 'La foto puede ser del propio yo. Imperativo e intención tienen eficacia enunciativa; su cumplimiento material no está acreditado.'))
s='Q2023T09'
cases.append(case(s,[
 node('E1','Una fiebre cede','represented',s,[4]),
 node('E2','Se declara que hubo que dejarla ir','declared',s,[15,18],'yo','ella'),
 node('E3','Retirar el perfume sigue siendo una tarea','projected',s,[20],'yo','rastro sensible'),
 node('E4','La duración de los vínculos queda incierta','uncertain',s,[30,31,32]),
 node('E5','La transición de la fiebre vuelve','formally_repeated',s,[36,38,40]),
 node('E6','Partida e incertidumbre persisten al final','formally_repeated',s,[51,52,53,54])
],[edge('E1','E2','juxtaposed','Estado corporal figurado y relación tienen descripciones propias'),edge('E2','E3','projected','Terminar una relación no retira por sí solo su huella'),edge('E3','E4','juxtaposed','La pregunta por duración no se clausura'),edge('E1','E5','repeated','Se reitera una transición afirmada'),edge('E2','E6','repeated','La partida regresa junto a la incertidumbre')],
 'Tres relojes: transición figurada afirmada, separación declarada y eliminación de la huella todavía proyectada.',
 'No reducir el texto a falta de desenlace: sí representa una transición. Fiebre es imagen, no diagnóstico ni certificado de curación.'))
s='Q2017T04'
cases.append(case(s,[
 node('F1','El corazón del tú guarda sus sentimientos','declared',s,[1,2],'tú','propia defensa'),
 node('F2','Se pregunta si ese cierre da seguridad','evaluated',s,[3,4],'voz','seguridad del tú'),
 node('F3','La caída no equivale al final','declared',s,[9,10]),
 node('F4','Mi refugio se ofrece si cae tu defensa','conditional',s,[31,32],'yo','tú'),
 node('F5','La oferta condicional se reitera','formally_repeated',s,[47,48,49,50,51,52],'yo','tú')
],[edge('F1','F2','evaluative','La defensa se examina por su eficacia'),edge('F2','F4','conditional','Se ofrece acceso a otra protección'),edge('F3','F4','conditional','Caer deja abierta una posibilidad'),edge('F4','F5','repeated','El cierre sostiene disponibilidad')],
 'La seguridad se ofrece como relación disponible, no como rescate ya ocurrido.',
 'Las dos fortalezas tienen posesores distintos. La caída del tú está condicionada; no dibujar entrada y salvación como hechos.'))
s='Q2017T07'
cases.append(case(s,[
 node('A1','Aparición ofrecida al ser invocada','conditional',s,[5,6],'yo','tú'),
 node('A2','Brazos que nombran al otro como presa','declared',s,[17,18,19],'yo','nueva presa'),
 node('A3','El amor puede convertirse en cicatriz','declared',s,[20,21,22,23]),
 node('A4','La deuda se exige sin resto','declared',s,[32,33],'yo','tú'),
 node('A5','Se impone sentir amor; al final se pregunta su necesidad','evaluated',s,[34,35,37,38,39,40])
],[edge('A1','A2','evaluative','La aparente disponibilidad incluye captura'),edge('A2','A4','declared','La atadura recibe forma de deuda'),edge('A3','A4','juxtaposed','El coste corporal y la exigencia coexisten'),edge('A4','A5','evaluative','Nombrar amor no garantiza cuidado')],
 'La cercanía se organiza como captura y deuda, aunque conserve vocabulario de amor.',
 'No identidad probada de todas las voces ni historia de una sola víctima. Las formas futuras no se convierten en hechos cumplidos.'))
s='Q2023T08'
cases.append(case(s,[
 node('C1','Se declara desgaste y repetición de daño','declared',s,[1,2,3,5],'yo'),
 node('C2','Se rechaza el rescate dentro del ahogo erótico','imperative',s,[15],'yo','destinatario posible'),
 node('C3','El vínculo se presenta como duradero','declared',s,[17,18,19,20],'yo','tú'),
 node('C4','La atracción se nombra también como amenaza','evaluated',s,[22,23,24,25,26,27,28,29,30]),
 node('C5','La atadura regresa después de la advertencia','formally_repeated',s,[32,33,34,35],'yo','tú')
],[edge('C1','C2','imperative','Reconocer desgaste no lleva a pedir salida'),edge('C2','C3','declared','La negativa al rescate conserva vínculo'),edge('C3','C4','evaluative','La atracción adquiere un coste explícito'),edge('C4','C5','repeated','La advertencia no reemplaza la entrega')],
 'El cierre mantiene la atadura después de nombrar su amenaza.',
 'No lectura clínica ni prueba de consentimiento fuera del texto. El ahogo es figurado; devoción y advertencia pueden coexistir.'))
levels={
 'Q2007T03':('Enunciación y autorrepresentación figurada','Se verifica la recurrencia de la frase; su contenido futuro no se acredita como conducta ya abandonada.'),
 'Q2023T05':('Ruptura figurada, identidad relacional y consejo','Se afirma una ruptura figurada; después el yo se define mediante el tú y lo adorado. No se acredita que toda dependencia termine.'),
 'Q2005T06':('Práctica representada y reiteración lírica','Reproducir la canción sí se presenta como práctica; regreso o alivio no quedan acreditados.'),
 'Q2007T09':('Proyecto e imperativo junto a acto figurado previo','La carga se declara enterrada; el descarte de la fotografía y el olvido no quedan acreditados como cumplidos.'),
 'Q2023T09':('Cambio figurado afirmado, partida declarada y proyecto sensible','Sí hay transición de la fiebre y partida declaradas; retirar el perfume permanece futuro y el vínculo conserva incertidumbre.'),
 'Q2017T04':('Relación figurada y disponibilidad condicional','La oferta existe en la enunciación; ni caída concreta ni entrada efectiva en el refugio se representan en los anclajes.'),
 'Q2017T07':('Autoridad enunciativa, amenaza y valoración figurada','La deuda se exige y la captura se formula; los futuros no son por sí solos resultados cumplidos.'),
 'Q2023T08':('Imperativo de no rescate y atadura figurada reiterada','Se mantiene la posición ante el vínculo después de la advertencia; no hay salida representada.'),
}
for c in cases:
 c['level_es'],c['outcome_es']=levels[c['song_id']]
 for n in c['nodes']:
  n['source_position_min']=min(int(i[-3:]) for i in n['source_ids'])
  n['source_position_max']=max(int(i[-3:]) for i in n['source_ids'])
valid_ids={l['line_id'] for s in songs.values() for l in s['lines'] if l['text'] and not l['is_section_label']}
for c in cases:
 for n in c['nodes']:assert set(n['source_ids'])<=valid_ids
out={
 'schema':'qotsa-literary-state-maps-v1',
 'phase':'Secondary source-based literary analysis after context-probe results; not preregistered labels or automatic extraction.',
 'source_prepared_sha256':hashlib.sha256(prepared.read_bytes()).hexdigest(),
 'claim_es':'En estos casos, reconocer el coste, declarar una salida y representarla como cumplida son operaciones distintas. La repetición puede conservar esa distancia.',
 'scope_es':'Ocho casos escogidos para lectura comparada; no muestra de prevalencia ni clasificación exhaustiva de arcos en 88 canciones.',
 'drawing_contract':{'x_axis':'Orden de los pasajes en la transcripción, no tiempo del mundo ni años transcurridos.','lanes':['Lo representado o declarado','Lo pedido, proyectado o condicionado','Lo que la forma repite o revalúa'],'edge_warning':'Aristas describen una relación textual; salvo explicitación, no causalidad ni identidad de voces.','colors':'Categorías lingüísticas/narrativas, no grados de madurez, calidad, verdad externa ni emoción.'},
 'status_legend':{'represented':'Un cambio o práctica se presenta como ocurrido dentro de una formulación, con nivel figurado conservado.','declared':'Posición o situación afirmada por una voz; no verificación externa.','projected':'Contenido futuro/intención, cumplimiento no establecido.','conditional':'Relación o alternativa dependiente de condición; no realización afirmada.','imperative':'Orden, exhortación o petición; no prueba de cumplimiento.','evaluated':'Pregunta, valoración o contraste.','uncertain':'Incertidumbre explícita.','formally_repeated':'Recurrencia verbal localizada, sin asumir estabilidad total de su sentido.'},
 'comparisons':[{'id':'LC01','title_es':'La salida que se dice y la repetición que ocurre','song_ids':['Q2007T03','Q2023T05'],'finding_es':'Designer hace retornar la declaración de no repetirse; Parade combina obediencia, pregunta por el precio y ruptura figurada con identidad todavía definida por el tú. La diferencia no autoriza una biografía de maduración.'},{'id':'LC02','title_es':'Separar el vínculo no elimina su huella','song_ids':['Q2005T06','Q2007T09','Q2023T09'],'finding_es':'Reproducir, enterrar y retirar un olor son operaciones distintas sobre una presencia residual. En Emotion Sickness conviven transición afirmada, partida declarada y eliminación proyectada.'},{'id':'LC03','title_es':'Cercanía no es todavía cuidado','song_ids':['Q2017T04','Q2017T07','Q2023T08'],'finding_es':'La protección ofrecida, la captura con deuda y el rescate rechazado pueden estar cerca por asunto y diferir por quién dispone de la salida.'}],
 'cases':cases,
 'validation':{'cases':len(cases),'nodes':sum(len(c['nodes']) for c in cases),'all_source_ids_nonempty_and_valid':True,'full_lyrics_exported':False}
}
(root/'literary-state-maps.es.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(out['validation'])
