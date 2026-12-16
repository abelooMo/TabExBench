"""Load a pinned UCI snapshot. Cache archives locally without extracting files."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

# ID, slug, target, two axes, numeric controls, categorical controls
SPECS = [
    (165, 'concrete+compressive+strength', 'strength', 'age cement', 'slag ash water plasticizer coarse fine', ''),
    (291, 'airfoil+self+noise', 'noise', 'frequency velocity', 'angle chord thickness', ''),
    (294, 'combined+cycle+power+plant', 'PE', 'AT V', 'AP RH', ''),
    (243, 'yacht+hydrodynamics', 'resistance', 'froude prismatic', 'position ratio beam draft', ''),
    (9, 'auto+mpg', 'mpg', 'weight horsepower', 'cyl displacement acceleration year', 'origin'),
    (1, 'abalone', 'rings', 'length diameter', 'height whole shucked viscera shell', 'sex'),
    (275, 'bike+sharing+dataset', 'cnt', 'temp hum', 'yr holiday workingday windspeed', 'weekday'),
    (477, 'real+estate+valuation+data+set', 'price', 'age mrt', 'date stores lat lon', ''),
    (560, 'seoul+bike+sharing+demand', 'rentals', 'temperature humidity', 'wind visibility solar rain snow', 'hour holiday'),
    (186, 'wine+quality', 'quality', 'alcohol acidity', 'volatile citric sugar chlorides free total density ph sulphates', ''),
]

HASHES = {
    1: '755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4',
    165: 'dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7',
    186: '3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4',
    243: 'aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac',
    275: 'b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401',
    291: '5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c',
    294: 'cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a',
    477: 'aa437bdac3ca23200258a0a58d251c0af90651aeaf7c7a07aaa714f0f9f25e2c',
    560: '139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4',
    9: '5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003',
}


def archive(i, slug):
    path = Path('data') / f'{i}.zip'
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(f'https://archive.ics.uci.edu/static/public/{i}/{slug}.zip', timeout=60) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != HASHES[i]:
        raise ValueError(f'Unexpected UCI archive {i}. Verify the source before updating the digest.')
    if not path.exists():
        path.write_bytes(raw)
    return ZipFile(path)


def read(i, z):
    if i in (165, 294, 477):
        filename = next(f for f in z.namelist() if f.endswith(('.xls', '.xlsx')))
        with z.open(filename) as source:
            df = pd.read_excel(source, sheet_name=0)
        if i == 165:
            df.columns = 'cement slag ash water plasticizer coarse fine age strength'.split()
        if i == 477:
            df.columns = 'id date age mrt stores lat lon price'.split()
        return df
    if i == 275:
        return pd.read_csv(z.open('day.csv'))
    if i == 560:
        df = pd.read_csv(z.open('SeoulBikeData.csv'), encoding='latin1')
        df.columns = 'date rentals hour temperature humidity wind visibility dew solar rain snow season holiday open'.split()
        return df[df.open == 'Yes']
    if i == 186:
        df = pd.read_csv(z.open('winequality-red.csv'), sep=';')
        df.columns = 'acidity volatile citric sugar chlorides free total density ph sulphates alcohol quality'.split()
        return df
    file, fields = {
        291: ('airfoil_self_noise.dat', 'frequency angle chord velocity thickness noise'),
        243: ('yacht_hydrodynamics.data', 'position prismatic ratio beam draft froude resistance'),
        9: ('auto-mpg.data', 'mpg cyl displacement horsepower weight acceleration year origin'),
        1: ('abalone.data', 'sex length diameter height whole shucked viscera shell rings'),
    }[i]
    cols = fields.split()
    df = pd.read_csv(z.open(file), sep=',' if i == 1 else r'\s+', header=None,
                     na_values='?', usecols=range(len(cols)))
    df.columns = cols
    return df


def uci_tables():
    for i, slug, target, axes, controls, cats in SPECS:
        with archive(i, slug) as z:
            df = read(i, z).drop_duplicates().dropna()
        cols = (axes + ' ' + controls + ' ' + cats).split()
        x = pd.get_dummies(df[cols], columns=cats.split(), dtype=float)
        yield 'UCI/' + slug.replace('+', '_'), x.to_numpy(float), df[target].to_numpy(float), axes.split()
