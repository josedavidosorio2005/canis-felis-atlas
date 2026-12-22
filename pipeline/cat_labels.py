"""Identification of every loose piece of the two cat source models (westerly, CC BY).

Keys are component numbers produced by `components.py` (largest first, deterministic);
only the left side and the midline are listed, the right side is a mirror image.
"""

def _seq(prefix, ids, start=1):
    return {i: f'{prefix}{n}' for n, i in enumerate(ids, start)}

BONES = {
    46: 'cranium', 58: 'mandibula', 63: 'coxae',
    **_seq('c', [80, 123, 124, 118, 122, 115, 100]),
    **_seq('t', [105, 110, 111, 107, 108, 104, 109, 112, 103, 102, 106, 120, 119]),
    **_seq('l', [121, 98, 91, 86, 85, 81, 79]),
    90: 'sacrum',
    **_seq('cd', [92, 99, 113, 117, 114, 128, 129, 131, 135, 134, 133, 136, 143, 147, 146, 145, 148]),
    127: 'st1', **_seq('st', [142, 141, 140, 139, 138, 137], 2), 144: 'st8',
    **_seq('rib', [169, 171, 172, 170, 168, 167, 175, 174, 173, 177, 179, 176, 178]),
    **_seq('cc', [163, 162, 161, 160, 159, 158, 157, 165, 156, 155, 154, 153, 240]),
    200: 'scapula', 202: 'humerus', 198: 'radius', 210: 'ulna',
    197: 'carp_ri', 226: 'carp_u', 227: 'carp_acc', 201: 'carp_2', 209: 'carp_3', 220: 'carp_4',
    193: 'mc1', 196: 'mc2', 205: 'mc3', 213: 'mc4', 225: 'mc5',
    192: 'fp1', 194: 'fp2', 204: 'fp3', 217: 'fp4', 228: 'fp5',
    191: 'fm2', 203: 'fm3', 218: 'fm4', 234: 'fm5',
    188: 'fd1', 195: 'fd2', 207: 'fd3', 230: 'fd4', 239: 'fd5',
    199: 'femur', 221: 'patella', 206: 'tibia', 236: 'fibula',
    208: 'talus', 211: 'calcaneus', 212: 'tars_c', 214: 'tars_12', 223: 'tars_3', 229: 'tars_4',
    216: 'mt2', 224: 'mt3', 232: 'mt4', 235: 'mt5',
    219: 'hp2', 233: 'hp3', 238: 'hp4', 242: 'hp5',
    215: 'hm2', 231: 'hm3', 241: 'hm4', 244: 'hm5',
    222: 'hd2', 237: 'hd3', 243: 'hd4', 245: 'hd5',
    # teeth: du = upper arcade, dl = lower arcade
    152: 'du_i1', 166: 'du_i2', 181: 'du_i3', 184: 'du_c', 185: 'du_p2', 187: 'du_p3', 190: 'du_p4',
    151: 'dl_i1', 164: 'dl_i2', 180: 'dl_i3', 182: 'dl_c', 183: 'dl_p3', 186: 'dl_p4', 189: 'dl_m1',
}

# muscle pieces: component -> (id, bilateral piece that must be split at the midline)
MUSCLES = {
    256: 'levator_nasolabialis', 287: 'caninus', 265: 'orbicularis_oculi', 280: 'orbicularis_oris',
    337: 'retractor_anguli_oculi', 275: 'buccinator', 288: 'malaris', 326: 'frontoscutularis',
    311: 'zygomaticus', 331: 'masseter', 303: 'digastricus', 277: 'obliquus_capitis_cranialis',
    286: 'sternomastoideus', 299: 'cleidomastoideus', 242: 'obliquus_capitis_caudalis',
    309: 'omotransversarius', 279: 'serratus_cervicis', 289: 'serratus_thoracis',
    385: 'deltoideus_acromialis', 376: 'deltoideus_scapularis', 327: 'supraspinatus', 354: 'infraspinatus',
    345: 'teres_major', 291: 'obliquus_externus', 310: 'obliquus_internus',
    342: 'biceps_brachii', 359: 'brachialis', 364: 'triceps_laterale', 333: 'triceps_longum', 346: 'anconeus',
    323: 'tensor_fasciae_antebrachii', 315: 'brachioradialis', 319: 'extensor_carpi_radialis',
    305: 'extensor_digitorum_communis', 336: 'extensor_digitorum_lateralis', 378: 'extensor_carpi_ulnaris',
    308: 'abductor_digiti1_longus', 341: 'pronator_teres', 321: 'flexor_carpi_radialis', 343: 'flexor_carpi_ulnaris',
    328: 'flexor_digitorum_superficialis', 307: 'flexor_digitorum_profundus', 314: 'interossei_manus', 372: 'abductor_digiti5',
    325: 'sartorius', 312: 'rectus_femoris', 349: 'tensor_fasciae_latae', 300: 'vastus_lateralis',
    295: 'gluteus_medius', 278: 'gluteus_superficialis', 273: 'gluteofemoralis', 301: 'biceps_femoris',
    304: 'semitendinosus', 263: 'semimembranosus', 353: 'tibialis_cranialis', 362: 'extensor_digitorum_longus',
    384: 'fibularis_longus', 388: 'extensor_digitorum_lateralis_pedis', 392: 'fibularis_brevis',
    329: 'gastrocnemius', 370: 'soleus', 334: 'flexor_digitorum_superficialis_pedis', 356: 'interossei_pedis',
    283: 'lig_sacrotuberale', 255: 'coccygeus',
}
BILATERAL = {
    170: 'levator_anguli_oculi', 145: 'frontalis', 117: 'temporalis', 152: 'mylohyoideus',
    211: 'rectus_capitis_dorsalis', 131: 'sternocephalicus', 201: 'sternohyoideus', 21: 'brachiocephalicus',
    130: 'rhomboideus', 64: 'trapezius', 24: 'latissimus_dorsi', 96: 'pectoralis_descendens',
    89: 'pectoralis_transversus', 109: 'pectoantebrachialis', 84: 'pectoralis_profundus',
    218: 'interspinales', 123: 'erector_spinae', 124: 'rectus_abdominis', 90: 'gracilis', 91: 'adductor',
    161: 'sacrocaudales',
}
