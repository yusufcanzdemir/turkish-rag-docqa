# Data

The source documents are public documents published by ÖSYM (Ölçme, Seçme ve Yerleştirme Merkezi).
They are **not redistributed** in this repository. Download them from the links below into `data/raw/`.

## Layout

| Folder            | Contents                                   | In git? |
|-------------------|--------------------------------------------|---------|
| `data/raw/`       | Original PDFs, downloaded manually         | No      |
| `data/processed/` | Parsed text and chunks (generated)         | No      |
| `data/eval/`      | Hand-made evaluation question set          | Yes     |

## Sources

| File name | Title | Year | Pages | Source URL | Downloaded on |
|-----------|-------|------|-------|------------|---------------|
| `basvuru_kilavuz06022026.pdf` | 2026 Yükseköğretim Kurumları Sınavı (YKS) Kılavuzu | 2026 | 146 | [dokuman.osym.gov.tr](https://dokuman.osym.gov.tr/pdfdokuman/2026/YKS/basvuru_kilavuz06022026.pdf) | 2026-10-11 |
| `basvuru-kilavuzu-pijez5-06105839.pdf` | 2026 Akademik Personel ve Lisansüstü Eğitimi Giriş Sınavı (ALES) Başvuru Kılavuzu | 2026 | 38 | [dokuman.osym.gov.tr](https://dokuman.osym.gov.tr/web/2026/10/basvuru-kilavuzu-pijez5-06105839.pdf) | 2026-10-11 |
| `basvuru-kilavuzu-8g5h1l-29160339.pdf` | 2026 Yabancı Dil Bilgisi Seviye Tespit Sınavı (YDS/2) Kılavuzu | 2026 | 31 | [dokuman.osym.gov.tr](https://dokuman.osym.gov.tr/web/2026/9/basvuru-kilavuzu-8g5h1l-29160339.pdf) | 2026-10-11 |
| `basvuru-kilavuzu-7oeck0-08135106.pdf` | 2026 YÖK Öncelikli Alanlardaki Doktora Programlarına Öğrenci Seçme Sınavı (2026-YÖK-YKDS) Kılavuzu | 2026 | 21 | [dokuman.osym.gov.tr](https://dokuman.osym.gov.tr/web/2026/10/basvuru-kilavuzu-7oeck0-08135106.pdf) | 2026-10-11 |
| `bm_yk26d06022026.pdf` | ÖSYM Başvuru Merkezleri (table, exported from Excel) | 2026 | 76 | [dokuman.osym.gov.tr](https://dokuman.osym.gov.tr/pdfdokuman/2026/YKS/bm_yk26d06022026.pdf) | 2026-10-11 |
| `2026-yuksekogretim-programlari-ve-kontenjanlari-kilavuzu-90wzzd-04155310.pdf` | 2026 YKS Yükseköğretim Programları ve Kontenjanları Kılavuzu (table-heavy: ~30,000 programme rows) | 2026 | 775 | [dokuman.osym.gov.tr](https://dokuman.osym.gov.tr/web/2026/8/2026-yuksekogretim-programlari-ve-kontenjanlari-kilavuzu-90wzzd-04155310.pdf) | 2026-10-18 |

File names are kept as published by ÖSYM so each file can be traced back to its source.

**Downloading:** open each link in a web browser and save the file into `data/raw/` under the
file name in the first column. ÖSYM's server answers scripted downloads (curl, Python) with an
"Erişim Engellendi" (access denied) page instead of the PDF, so download them by hand. The links
were taken from ÖSYM's "Kılavuz ve Başvuru Bilgileri" pages of each exam (2026-YKS, 2026-ALES/3,
2026-YDS/2, 2026-YÖK-YKDS).

**Check the files:** the evaluation set refers to pages of exactly these versions. ÖSYM sometimes
publishes an updated guide under a new file name (for 2026-YÖK-YKDS the guide page now links
`basvuru-kilavuzu-kdr4l9-16103954.pdf`, and the original link of the version used here no longer works); use the versions below. A copy of the exact files can be requested from the author.

| File name | Pages | SHA-256 |
|-----------|-------|---------|
| `basvuru_kilavuz06022026.pdf` | 146 | `67c0aba07a942365e8ee059ef1c63a91151a3b02267d463c58681dd9ce6603c1` |
| `basvuru-kilavuzu-pijez5-06105839.pdf` | 38 | `d23dee610ca07ed93e0c584bb33bf20aee1f802d7ed8e876ace1f7e0872c3bc1` |
| `basvuru-kilavuzu-8g5h1l-29160339.pdf` | 31 | `7ed36205b285b9a5dc1f92b5b10ee92ab46cd689a64715ca8e9803a8739f9460` |
| `basvuru-kilavuzu-7oeck0-08135106.pdf` | 21 | `53d8fee35bcbe39fab3cc1936e8bceff6af070c3647f49434e738283188e5088` |
| `bm_yk26d06022026.pdf` | 76 | `bc4cfd04edaa85928d196566d71b1c608523cbffdd262a589b5b519886fde43b` |
| `2026-yuksekogretim-programlari-ve-kontenjanlari-kilavuzu-90wzzd-04155310.pdf` | 775 | `7fc4d65a33328782bdd6737df0c777492ceb4353e1d3de15980d826b39b7309b` |

```bash
sha256sum data/raw/*.pdf          # Linux
shasum -a 256 data/raw/*.pdf      # macOS
```

## MEB biology textbooks (second document set)

`configs/meb_biology.yaml` runs the same pipeline on three textbooks of the Turkish Ministry of
National Education (MEB), published as PDFs on [tymm.meb.gov.tr](https://tymm.meb.gov.tr)
("Türkiye Yüzyılı Maarif Modeli", Ortaöğretim). Download them into **`data/raw/meb/`** (scripted
downloads work here); their metadata is in [`sources_meb.yaml`](sources_meb.yaml). The ÖSYM
evaluation set does not use them.

| File name | Title | Pages | Book page | SHA-256 |
|-----------|-------|-------|-----------|---------|
| `biyoloji-dersi-9sinif-ders-kitabi_20261006_220008_456.pdf` | Biyoloji 9. Sınıf Ders Kitabı (updated 2026-10-06) | 184 | [kitap/36](https://tymm.meb.gov.tr/kitap/36/biyoloji-dersi-9sinif-ders-kitabi) | `6ba1b122ed5095c9aff26053cf48060fc409c74514a2adab322e366710e6fa0d` |
| `biyoloji-dersi-10sinif-ders-kitabi_20261013_171142_303.pdf` | Biyoloji 10. Sınıf Ders Kitabı (updated 2026-10-13) | 192 | [kitap/71](https://tymm.meb.gov.tr/kitap/71/biyoloji-dersi-10sinif-ders-kitabi) | `273ef257569fda080003fd8c1b93f63794c3983294ff730b98eb617c4acd8fbf` |
| `biyoloji-dersi-11sinif-ders-kitabi_20261004_221656_902.pdf` | Biyoloji 11. Sınıf Ders Kitabı (updated 2026-10-04) | 239 | [kitap/400](https://tymm.meb.gov.tr/kitap/400/biyoloji-dersi-11sinif-ders-kitabi) | `3c5a328edb58de286ec059c1e4371c2e2411b94b89e3a59b5be2eaed6433b65f` |

```bash
mkdir -p data/raw/meb && cd data/raw/meb
for f in biyoloji-dersi-9sinif-ders-kitabi_20261006_220008_456 \
         biyoloji-dersi-10sinif-ders-kitabi_20261013_171142_303 \
         biyoloji-dersi-11sinif-ders-kitabi_20261004_221656_902; do
  curl -fLO "https://tymm.meb.gov.tr/assets/pdf/$f.pdf"
done
```

MEB replaces a book's PDF under a new file name when it updates the book; the hashes identify
the versions used here.

## Licensing

All documents remain the property of ÖSYM and are used here for academic research purposes only.
The MEB textbooks state "Her hakkı saklıdır ve Millî Eğitim Bakanlığına aittir" (all rights
reserved by the Ministry); they are only read locally and are neither committed nor
redistributed.
