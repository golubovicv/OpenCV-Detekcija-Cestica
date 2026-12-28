import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from detekcija import detektuj

KOLONE = ('centroid_x', 'centroid_y', 'area_px', 'major_axis_px',
          'minor_axis_px', 'orientation_deg')


def sacuvaj(putanja, redovi):
    with putanja.open('w', newline='', encoding='utf-8') as fajl:
        pisac = csv.writer(fajl)
        pisac.writerow(KOLONE)
        for x, y, p, a, b, ugao in redovi:
            pisac.writerow([f'{x:.4f}', f'{y:.4f}', p, f'{a:.4f}',
                            f'{b:.4f}', f'{round(ugao, 4) % 180:.4f}'])


def nacrtaj(slika, redovi, putanja):
    for x, y, _, a, b, ugao in redovi:
        uglovi = cv2.boxPoints(((x, y), (a, b), ugao))
        cv2.polylines(slika, [np.rint(uglovi).astype(np.int32)], True,
                      (40, 255, 60), 2, cv2.LINE_AA)
    ok, podaci = cv2.imencode('.jpg', slika, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise OSError(f'Ne mogu da sačuvam {putanja}')
    podaci.tofile(putanja)


def main():
    parser = argparse.ArgumentParser(description='Detekcija feromagnetnih čestica')
    parser.add_argument('--images', type=Path, default=Path('images'))
    parser.add_argument('--out', type=Path, default=Path('predictions'))
    parser.add_argument('--viz', type=Path, help='Folder za slike sa okvirima')
    args = parser.parse_args()
    formati = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}
    slike = sorted(f for f in args.images.glob('*') if f.suffix.lower() in formati)
    if not slike:
        parser.error(f'Nema slika u folderu {args.images}')
    if len({f.stem.lower() for f in slike}) != len(slike):
        parser.error('Svaka slika mora imati jedinstveno ime bez ekstenzije.')
    if args.viz and args.viz.resolve() == args.images.resolve():
        parser.error('Odvoji vizualizacije od ulaznih slika.')
    args.out.mkdir(exist_ok=True, parents=True)
    if args.viz:
        args.viz.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    for f in slike:
        slika = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        if slika is None:
            raise ValueError(f'Ne mogu da otvorim {f}')
        redovi = detektuj(slika)
        sacuvaj(args.out / (f.stem + '.csv'), redovi)
        if args.viz:
            nacrtaj(slika, redovi, args.viz / (f.stem + '.jpg'))
        print(f'{f.name}: {len(redovi)} čestica')


if __name__ == '__main__':
    main()
