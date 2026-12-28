/**
 * Bundle streamlined 5-issue CardioPatch web app + 6 real patient CSV strips
 * into cardiopatch_5class_reliable/firmware/src/web_assets.h.
 */

import fs from 'node:fs';
import path from 'node:path';
import { gzipSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FW_DIR = path.resolve(__dirname, '..');
const PROJ_DIR = path.resolve(FW_DIR, '..');
const WEB_DIR = path.join(PROJ_DIR, 'web');
const OUT_HEADER = path.join(FW_DIR, 'src', 'web_assets.h');

const ASSETS = [
  { uri: '/index.html', file: 'index.html', contentType: 'text/html; charset=utf-8' },
  { uri: '/manifest.webmanifest', file: 'manifest.webmanifest', contentType: 'application/manifest+json; charset=utf-8' },
  { uri: '/css/mobile.css', file: 'css/mobile.css', contentType: 'text/css; charset=utf-8' },
  { uri: '/js/app.js', file: 'js/app.js', contentType: 'application/javascript; charset=utf-8' },
  { uri: '/js/charts.js', file: 'js/charts.js', contentType: 'application/javascript; charset=utf-8' },
  { uri: '/js/ecg_synthesizer.js', file: 'js/ecg_synthesizer.js', contentType: 'application/javascript; charset=utf-8' },
  { uri: '/js/pdf_report.js', file: 'js/pdf_report.js', contentType: 'application/javascript; charset=utf-8' },
  { uri: '/js/protocol.js', file: 'js/protocol.js', contentType: 'application/javascript; charset=utf-8' },
  { uri: '/js/transport.js', file: 'js/transport.js', contentType: 'application/javascript; charset=utf-8' },
  { uri: '/samples/normal.csv', file: 'samples/normal.csv', contentType: 'text/csv; charset=utf-8' },
  { uri: '/samples/slow.csv', file: 'samples/slow.csv', contentType: 'text/csv; charset=utf-8' },
  { uri: '/samples/fast.csv', file: 'samples/fast.csv', contentType: 'text/csv; charset=utf-8' },
  { uri: '/samples/irreg.csv', file: 'samples/irreg.csv', contentType: 'text/csv; charset=utf-8' },
  { uri: '/samples/extra.csv', file: 'samples/extra.csv', contentType: 'text/csv; charset=utf-8' },
  { uri: '/samples/wide.csv', file: 'samples/wide.csv', contentType: 'text/csv; charset=utf-8' }
];

function toSymbol(uri) {
  return 'kAsset_' + uri.replace(/^\/+/, '').replace(/[^a-zA-Z0-9]/g, '_');
}

function formatByteArray(buf) {
  const lines = [];
  for (let i = 0; i < buf.length; i += 16) {
    const chunk = [];
    for (let j = i; j < Math.min(buf.length, i + 16); j++) {
      chunk.push('0x' + buf[j].toString(16).padStart(2, '0'));
    }
    lines.push('  ' + chunk.join(', '));
  }
  return lines.join(',\n');
}

const chunks = [];
chunks.push('#pragma once');
chunks.push('#include <stddef.h>');
chunks.push('#include <stdint.h>');
chunks.push('');
chunks.push('struct WebAsset {');
chunks.push('  const char* uri;');
chunks.push('  const char* contentType;');
chunks.push('  const uint8_t* data;');
chunks.push('  size_t len;');
chunks.push('};');
chunks.push('');

let totalRaw = 0;
let totalGz = 0;
const tableEntries = [];

console.log('Bundling 5-Issue CardioPatch web assets (gzipped):');
for (const asset of ASSETS) {
  const fullPath = path.join(WEB_DIR, asset.file);
  const raw = fs.readFileSync(fullPath);
  const gz = gzipSync(raw, { level: 9 });
  const sym = toSymbol(asset.uri);
  totalRaw += raw.length;
  totalGz += gz.length;

  chunks.push(`static const uint8_t ${sym}[${gz.length}] = {`);
  chunks.push(formatByteArray(gz));
  chunks.push('};');
  chunks.push('');

  tableEntries.push(
    `  { "${asset.uri}", "${asset.contentType}", ${sym}, ${gz.length} }`
  );

  console.log(
    `  ${asset.uri.padEnd(28)} ${String(raw.length).padStart(7)} B -> ${String(gz.length).padStart(6)} B gz`
  );
}

chunks.push(`static const WebAsset kWebAssets[] = {`);
chunks.push(tableEntries.join(',\n'));
chunks.push('};');
chunks.push('');
chunks.push(`static constexpr size_t kWebAssetCount = ${tableEntries.length};`);
chunks.push('');

fs.writeFileSync(OUT_HEADER, chunks.join('\n'), 'utf8');
console.log(
  `Generated ${OUT_HEADER}: ${tableEntries.length} assets, ${totalRaw} B raw -> ${totalGz} B (${(totalGz / 1024).toFixed(1)} KB) gzipped.`
);
