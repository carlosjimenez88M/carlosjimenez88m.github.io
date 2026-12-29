"""Códigos de lectura (primer codificador: Claude Opus 5.6, leyendo la letra completa). Libro de códigos en docstring.

tema     A amor/deseo/desamor de pareja | S social en sentido estricto | s social en sentido amplio (norma, migración, droga, consumo) | O otro (fiesta, familia, humor)
agente   quién causa el daño central según el texto: TU (la persona a la que se canta) | YO | IDENT (tercero con nombre, parentesco o cargo) | INDEF («alguien», «se», plural sin sujeto,
         «el asesino», «el culpable», abstracción) | AUSENCIA (falta, distancia, soledad, destino) | GEN (tú genérico) | NO (no hay daño central)
"""
BASE = {
 'ang-01': ('A', 'TU'), 'ang-02': ('S', 'INDEF'), 'ang-03': ('A', 'TU'), 'ang-04': ('O', 'IDENT'), 'ang-05': ('A', 'AUSENCIA'), 'ang-06': ('S', 'INDEF'), 'ang-07': ('S', 'GEN'), 'ang-08': ('S', 'INDEF'),
 'ang-09': ('A', 'NO'), 'ang-10': ('A', 'TU'), 'ang-11': ('S', 'IDENT'), 'ang-12': ('O', 'NO'),
 'fal-01': ('A', 'TU'), 'fal-02': ('O', 'INDEF'), 'fal-03': ('A', 'TU'), 'fal-04': ('A', 'TU'), 'fal-05': ('A', 'AUSENCIA'), 'fal-06': ('S', 'INDEF'), 'fal-07': ('O', 'IDENT'), 'fal-08': ('O', 'NO'),
 'fal-09': ('s', 'IDENT'), 'fal-10': ('A', 'NO'), 'fal-11': ('A', 'NO'),
 'nin-01': ('A', 'NO'), 'nin-02': ('A', 'NO'), 'nin-03': ('A', 'NO'), 'nin-04': ('A', 'AUSENCIA'), 'nin-05': ('S', 'INDEF'), 'nin-06': ('s', 'AUSENCIA'), 'nin-07': ('A', 'NO'), 'nin-08': ('A', 'NO'),
 'nin-09': ('A', 'TU'), 'nin-10': ('A', 'TU'), 'nin-11': ('A', 'AUSENCIA'), 'nin-12': ('s', 'IDENT')}
# Confirmación (1997-2015): códigos asignados leyendo la letra, antes de calcular persona o deriva.
EXT = {
 'sue-01': ('A', 'NO'), 'sue-02': ('A', 'NO'), 'sue-03': ('A', 'AUSENCIA'), 'sue-04': ('O', 'NO'), 'sue-05': ('A', 'NO'), 'sue-06': ('A', 'TU'), 'sue-07': ('A', 'NO'), 'sue-08': ('A', 'AUSENCIA'),
 'sue-09': ('s', 'AUSENCIA'), 'sue-10': ('S', 'IDENT'), 'sue-11': ('A', 'AUSENCIA'), 'sue-12': ('A', 'NO'),
 'rev-01': ('S', 'INDEF'), 'rev-02': ('A', 'IDENT'), 'rev-03': ('S', 'INDEF'), 'rev-04': ('A', 'AUSENCIA'), 'rev-05': ('S', 'IDENT'), 'rev-06': ('A', 'TU'), 'rev-07': ('A', 'TU'), 'rev-08': ('A', 'NO'),
 'rev-09': ('A', 'NO'), 'rev-10': ('A', 'TU'), 'rev-11': ('s', 'INDEF'), 'rev-12': ('O', 'NO'),
 'com-01': ('A', 'IDENT'), 'com-02': ('A', 'TU'), 'com-03': ('A', 'AUSENCIA'), 'com-04': ('A', 'TU'), 'com-05': ('A', 'TU'), 'com-06': ('A', 'AUSENCIA'), 'com-07': ('A', 'NO'), 'com-08': ('A', 'NO'),
 'com-09': ('s', 'INDEF'), 'com-10': ('A', 'NO'), 'com-11': ('A', 'IDENT'), 'com-12': ('O', 'NO'),
 'dra-01': ('A', 'AUSENCIA'), 'dra-02': ('A', 'AUSENCIA'), 'dra-03': ('A', 'TU'), 'dra-04': ('O', 'IDENT'), 'dra-05': ('s', 'INDEF'), 'dra-06': ('O', 'AUSENCIA'), 'dra-07': ('O', 'AUSENCIA'), 'dra-08': ('S', 'INDEF'),
 'dra-09': ('s', 'IDENT'), 'dra-10': ('A', 'YO'), 'dra-11': ('A', 'NO'), 'dra-12': ('A', 'AUSENCIA'), 'dra-13': ('s', 'INDEF'),
 'cam-01': ('A', 'NO'), 'cam-02': ('A', 'TU'), 'cam-03': ('A', 'TU'), 'cam-04': ('A', 'AUSENCIA'), 'cam-05': ('A', 'TU'), 'cam-06': ('A', 'INDEF'), 'cam-07': ('A', 'NO'), 'cam-08': ('A', 'TU'), 'cam-09': ('A', 'NO'),
 'cam-10': ('S', 'IDENT')}
AJENAS = {'cam-10'}      # «Somos más americanos», de Los Tigres del Norte
