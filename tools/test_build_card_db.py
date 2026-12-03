#!/usr/bin/env python3
"""Tests for tools/build_card_db.py."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_card_db as bdb


class TestNormalization(unittest.TestCase):
    def test_number_normalized_cases(self) -> None:
        self.assertEqual(bdb.normalize_number('001'), '1')
        self.assertEqual(bdb.normalize_number('198'), '198')
        self.assertEqual(bdb.normalize_number('GG36'), 'GG36')
        self.assertEqual(bdb.normalize_number('TG05'), 'TG05')
        self.assertEqual(bdb.normalize_number('025'), '25')
        self.assertEqual(bdb.normalize_number('000'), '0')
        self.assertEqual(bdb.normalize_number(' swsh123 '), 'SWSH123')

    def test_name_normalized_accents_and_punctuation(self) -> None:
        self.assertEqual(bdb.normalize_name('Charizard ex'), 'charizard ex')
        self.assertEqual(bdb.normalize_name('Pokémon Catcher'), 'pokemon catcher')
        self.assertEqual(bdb.normalize_name('Tapu Koko-GX'), 'tapu koko gx')
        self.assertEqual(bdb.normalize_name('Mr.   Mime'), 'mr mime')
        self.assertEqual(bdb.normalize_name('Flabébé'), 'flabebe')


class TestSqliteSchemaAndQueries(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)
        self.db_path = self.root / 'cards.sqlite'

        sample_sets = [
            {
                'id': 'sv03',
                'name': 'Obsidian Flames',
                'serie': {'id': 'sv', 'name': 'Scarlet & Violet'},
                'releaseDate': '2023-08-11',
                'abbreviation': {'official': 'OBF'},
                'cardCount': {'official': 197, 'total': 230},
            },
            {
                'id': 'swsh12.5gg',
                'name': 'Crown Zenith Galarian Gallery',
                'serie': {'id': 'swsh', 'name': 'Sword & Shield'},
                'releaseDate': '2023-01-20',
                'tcgOnline': 'CRZ',
                'abbreviation': {'official': 'CRZ:GG'},
                'cardCount': {'official': 70, 'total': 70},
            },
            {
                'id': 'base1',
                'name': 'Base Set',
                'serie': {'id': 'base', 'name': 'Base'},
                'releaseDate': '1999-01-09',
                'tcgOnline': 'BS',
                'cardCount': {'official': 102, 'total': 102},
            },
        ]
        sample_cards = [
            (
                sample_sets[0],
                {
                    'id': 'sv03-125',
                    'localId': '125',
                    'name': 'Charizard ex',
                    'hp': 330,
                    'category': 'Pokemon',
                    'rarity': 'Double rare',
                    'regulationMark': 'G',
                    'image': 'https://assets.tcgdex.net/en/sv/sv03/125',
                },
            ),
            (
                sample_sets[2],
                {
                    'id': 'base1-058',
                    'localId': '058',
                    'name': 'Pikachu',
                    'hp': 40,
                    'category': 'Pokemon',
                    'rarity': 'Common',
                    'image': 'https://assets.tcgdex.net/en/base/base1/58',
                },
            ),
            (
                sample_sets[1],
                {
                    'id': 'swsh12.5gg-GG36',
                    'localId': 'GG36',
                    'name': 'Entei V',
                    'hp': 230,
                    'category': 'Pokemon',
                    'rarity': 'Ultra Rare',
                    'regulationMark': 'F',
                },
            ),
            (
                sample_sets[0],
                {
                    'id': 'sv03-186',
                    'localId': '186',
                    'name': 'Arven',
                    'category': 'Trainer',
                    'rarity': 'Uncommon',
                    'regulationMark': 'G',
                    'image': 'https://assets.tcgdex.net/en/sv/sv03/186',
                },
            ),
        ]

        records = [bdb.build_card_record(s, c) for s, c in sample_cards]
        self.stats = bdb.write_sqlite_database(
            self.db_path,
            records,
            total_sets=len(sample_sets),
        )
        self.conn = sqlite3.connect(str(self.db_path))
        self.addCleanup(self.conn.close)

    def test_fts5_finds_charizard_ex_and_pikachu(self) -> None:
        charizard_rows = self.conn.execute(
            """
            SELECT c.id, c.name
            FROM cards_fts
            JOIN cards c ON c.rowid = cards_fts.rowid
            WHERE cards_fts MATCH 'charizard ex'
            """
        ).fetchall()
        self.assertEqual(charizard_rows, [('sv03-125', 'Charizard ex')])

        pikachu_rows = self.conn.execute(
            """
            SELECT c.id, c.name
            FROM cards_fts
            JOIN cards c ON c.rowid = cards_fts.rowid
            WHERE cards_fts MATCH 'pikachu'
            """
        ).fetchall()
        self.assertEqual(pikachu_rows, [('base1-058', 'Pikachu')])

    def test_number_and_official_count_uses_index(self) -> None:
        plan_rows = self.conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT id, name
            FROM cards
            WHERE number_normalized = ? AND set_card_count_official = ?
            """,
            ('125', 197),
        ).fetchall()
        plan_text = ' '.join(str(row[-1]) for row in plan_rows)
        self.assertIn('idx_cards_number_official', plan_text)

        result = self.conn.execute(
            """
            SELECT id, set_code, serie_id, release_year
            FROM cards
            WHERE number_normalized = ? AND set_card_count_official = ?
            """,
            ('125', 197),
        ).fetchall()
        self.assertEqual(result, [('sv03-125', 'OBF', 'sv', 2023)])

    def test_secondary_indexes_and_stats(self) -> None:
        hp_plan = ' '.join(
            str(r[-1])
            for r in self.conn.execute(
                'EXPLAIN QUERY PLAN SELECT id FROM cards WHERE number_normalized = ? AND hp = ?',
                ('58', 40),
            ).fetchall()
        )
        self.assertIn('idx_cards_number_hp', hp_plan)

        set_plan = ' '.join(
            str(r[-1])
            for r in self.conn.execute(
                'EXPLAIN QUERY PLAN SELECT id FROM cards WHERE set_code = ? AND number_normalized = ?',
                ('CRZ:GG', 'GG36'),
            ).fetchall()
        )
        self.assertIn('idx_cards_set_code_number', set_plan)

        self.assertEqual(self.stats.total_sets, 3)
        self.assertEqual(self.stats.total_cards, 4)
        self.assertEqual(self.stats.missing_image_url, 1)
        self.assertGreater(self.stats.file_size_bytes, 0)


class TestSourceDirLoaders(unittest.TestCase):
    def test_json_source_dir_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'json_src'
            (src / 'sets').mkdir(parents=True)
            (src / 'cards').mkdir(parents=True)

            (src / 'sets.json').write_text(
                json.dumps(
                    [
                        {'id': 'sv03', 'name': 'Obsidian Flames'},
                        {'id': 'P-A', 'name': 'Promos-A'},
                    ]
                ),
                encoding='utf-8',
            )
            (src / 'sets' / 'sv03.json').write_text(
                json.dumps(
                    {
                        'id': 'sv03',
                        'name': 'Obsidian Flames',
                        'serie': {'id': 'sv', 'name': 'Scarlet & Violet'},
                        'releaseDate': '2023-08-11',
                        'abbreviation': {'official': 'OBF'},
                        'cardCount': {'official': 197, 'total': 230},
                        'cards': [{'id': 'sv03-001', 'localId': '001', 'name': 'Oddish'}],
                    }
                ),
                encoding='utf-8',
            )
            (src / 'sets' / 'P-A.json').write_text(
                json.dumps(
                    {
                        'id': 'P-A',
                        'name': 'Promos-A',
                        'serie': {'id': 'tcgp', 'name': 'Pokémon TCG Pocket'},
                        'releaseDate': '2024-10-30',
                        'cardCount': {'official': 0, 'total': 100},
                        'cards': [{'id': 'P-A-001', 'localId': '001', 'name': 'Potion'}],
                    }
                ),
                encoding='utf-8',
            )
            (src / 'cards' / 'sv03-001.json').write_text(
                json.dumps(
                    {
                        'id': 'sv03-001',
                        'localId': '001',
                        'name': 'Oddish',
                        'hp': 60,
                        'category': 'Pokemon',
                        'rarity': 'Common',
                        'regulationMark': 'G',
                        'image': 'https://assets.tcgdex.net/en/sv/sv03/001',
                    }
                ),
                encoding='utf-8',
            )
            (src / 'cards' / 'P-A-001.json').write_text(
                json.dumps(
                    {
                        'id': 'P-A-001',
                        'localId': '001',
                        'name': 'Potion',
                        'category': 'Trainer',
                        'rarity': 'Promo',
                    }
                ),
                encoding='utf-8',
            )

            out_db = root / 'out.sqlite'
            stats = bdb.build_database(
                output_path=out_db,
                source_dir=src,
                progress_cb=None,
            )
            self.assertEqual(stats.total_sets, 1)
            self.assertEqual(stats.total_cards, 1)

            conn = sqlite3.connect(str(out_db))
            try:
                row = conn.execute(
                    'SELECT number_normalized, set_code, serie_id, release_year FROM cards WHERE id = ?',
                    ('sv03-001',),
                ).fetchone()
                self.assertEqual(row, ('1', 'OBF', 'sv', 2023))
                self.assertIsNone(
                    conn.execute("SELECT id FROM cards WHERE id = 'P-A-001'").fetchone()
                )
            finally:
                conn.close()

            out_with_digital = root / 'out_digital.sqlite'
            digital_stats = bdb.build_database(
                output_path=out_with_digital,
                source_dir=src,
                include_digital=True,
                progress_cb=None,
            )
            self.assertEqual(digital_stats.total_sets, 2)
            self.assertEqual(digital_stats.total_cards, 2)

            conn2 = sqlite3.connect(str(out_with_digital))
            try:
                tcgp_row = conn2.execute(
                    'SELECT serie_id FROM cards WHERE id = ?',
                    ('P-A-001',),
                ).fetchone()
                self.assertEqual(tcgp_row, ('tcgp',))
            finally:
                conn2.close()

    def test_ts_cards_database_source_dir_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            set_dir = root / 'data' / 'Scarlet & Violet' / 'Obsidian Flames'
            set_dir.mkdir(parents=True)
            (root / 'data' / 'Scarlet & Violet' / 'Obsidian Flames.ts').write_text(
                """
                import { Set } from '../../interfaces'
                import serie from '../Scarlet & Violet'

                const set: Set = {
                    id: 'sv03',
                    name: {
                        en: 'Obsidian Flames',
                    },
                    serie: serie,
                    cardCount: {
                        official: 197,
                        total: 230,
                    },
                    releaseDate: '2023-08-11',
                    abbreviations: {
                        official: 'OBF',
                    },
                }

                export default set
                """,
                encoding='utf-8',
            )
            (set_dir / '125.ts').write_text(
                """
                import { Card } from '../../../interfaces'
                import Set from '../Obsidian Flames'

                const card: Card = {
                    set: Set,
                    name: {
                        en: 'Charizard ex',
                    },
                    rarity: 'Double rare',
                    category: 'Pokemon',
                    hp: 330,
                    regulationMark: 'G',
                }

                export default card
                """,
                encoding='utf-8',
            )

            out_db = root / 'ts_out.sqlite'
            stats = bdb.build_database(
                output_path=out_db,
                source_dir=root,
                progress_cb=None,
            )
            self.assertEqual(stats.total_sets, 1)
            self.assertEqual(stats.total_cards, 1)

            conn = sqlite3.connect(str(out_db))
            try:
                row = conn.execute(
                    'SELECT id, name_normalized, number_normalized, set_code, hp FROM cards'
                ).fetchone()
                self.assertEqual(row, ('sv03-125', 'charizard ex', '125', 'OBF', 330))
            finally:
                conn.close()


class TestErrorHandling(unittest.TestCase):
    def test_corrupt_cached_json_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / 'cache'
            cache_dir.mkdir(parents=True)
            (cache_dir / 'sets.json').write_text('{not-valid-json', encoding='utf-8')
            with bdb.TcgdexClient(cache_dir=cache_dir) as client:
                with self.assertRaises(ValueError):
                    client.get_sets()

    def test_http_error_not_swallowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / 'cache'
            with bdb.TcgdexClient(cache_dir=cache_dir, max_retries=0) as client:
                client._http.get_bytes = lambda _url: (404, {}, b'Not Found')  # type: ignore[method-assign]
                with self.assertRaises(bdb.HttpFetchError):
                    client.get_sets()


class TestCliDefaults(unittest.TestCase):
    def test_default_output_and_include_digital_flag(self) -> None:
        default_args = bdb.parse_args([])
        self.assertEqual(default_args.output, Path('assets/db/cards.sqlite'))
        self.assertFalse(default_args.include_digital)

        digital_args = bdb.parse_args(['--include-digital'])
        self.assertTrue(digital_args.include_digital)


if __name__ == '__main__':
    unittest.main()
