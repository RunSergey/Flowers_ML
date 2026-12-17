export function cropUrl(url: string | undefined, bbox: number[], original: number[], width?: number, height?: number) {
 if (!url || bbox.length !== 4 || !width || !height ||
     !bbox.every(Number.isInteger) || bbox[0] < 0 || bbox[1] < 0 ||
     bbox[0] >= bbox[2] || bbox[1] >= bbox[3] ||
     bbox[2] > width || bbox[3] > height ||
     bbox.every((value, index) => value === original[index])) return url;
 return `${url}?bbox=${bbox.join(',')}`;
}
