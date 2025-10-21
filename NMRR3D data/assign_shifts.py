import os
import sys
import json
import subprocess
import tempfile
from Bio.PDB import PDBParser
from pathlib import Path

sys.path.append('/root/csmotif-RNA-main')
from tools.bctab import BCTab
from tools.fraMotif import getMotif

NUS = {'G': ('N1', 'H1'), 'U': ('N3', 'H3')}

def extract_sequence_from_pdb(pdb_path):
    """从PDB提取RNA序列"""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('RNA', pdb_path)
    sequence, residues = [], []
    
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] == ' ':
                    resname = residue.resname.strip()
                    if resname in ['A', 'U', 'G', 'C']:
                        sequence.append(resname)
                        residues.append({
                            'resnum': residue.id[1],
                            'base': resname
                        })
    return ''.join(sequence), residues

def predict_structure_with_rnafold(sequence):
    """调用RNAfold预测二级结构"""
    try:
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.fa') as tmp:
            tmp.write(f">RNA\n{sequence}\n")
            tmp.flush()
            
            result = subprocess.run(
                ["RNAfold", "--noPS", tmp.name],
                capture_output=True,
                text=True,
                timeout=10
            )
            os.unlink(tmp.name)
            
            if result.returncode == 0:
                lines = result.stdout.strip().splitlines()
                if len(lines) >= 3:
                    # RNAfold输出: 行0=标题, 行1=序列, 行2=结构
                    struct = lines[2].split()[0]
                    if len(struct) == len(sequence):
                        return struct
    except Exception as e:
        print(f"    RNAfold错误: {e}")
    return None

def predict_shifts(pdb_path, CS_db):
    pdb_name = Path(pdb_path).stem
    print(f"\n处理 {pdb_name}...")
    
    # 提取序列
    sequence, residues = extract_sequence_from_pdb(pdb_path)
    if not sequence:
        print(f"  无RNA序列")
        return None, None, None
    
    print(f"  序列长度: {len(sequence)}")
    
    # 预测二级结构
    structure = predict_structure_with_rnafold(sequence)
    if not structure:
        print(f"  RNAfold失败")
        return None, None, None
    
    print(f"  RNAfold成功")
    
    # 预测化学位移
    predictions = {}
    for i, base in enumerate(sequence):
        if base not in NUS:
            continue
        
        resnum = residues[i]['resnum']
        try:
            idx, mode = getMotif('triplet', i, sequence, structure)
            if mode and isinstance(mode, list) and len(mode) >= 3:
                bd = '-'.join(mode[:3])
                if bd in CS_db.NH:
                    N, H = CS_db.NH[bd]
                    predictions[resnum] = {
                        'base': base,
                        'H': float(H),
                        'N': float(N),
                        'motif': bd,
                        'type': 'triplet'
                    }
        except:
            pass
    
    print(f"  预测数: {len(predictions)}")
    return predictions, sequence, structure

def main():
    print("="*80)
    print("使用RNAfold重新处理PDB数据")
    print("="*80)
    
    # 加载数据库
    print("\n加载NH.cs数据库...")
    CS = BCTab('/root/csmotif-RNA-main/tools/NH.cs')
    print(f" {len(CS.NH)} 个motif")
    
    # 获取PDB文件
    pdb_files = sorted(Path('pdbs').glob('*.pdb'))  # 处理所有文件
    print(f"\n处理 {len(pdb_files)} 个PDB文件")
    
    output_dir = Path('pdbs_processed_new')
    output_dir.mkdir(exist_ok=True)
    
    success = 0
    total_preds = 0
    
    for pdb_file in pdb_files:
        pdb_name = pdb_file.stem
        
        try:
            predictions, sequence, structure = predict_shifts(str(pdb_file), CS)
            
            if predictions is None:
                continue
            
            # 保存结果
            if len(predictions) > 0:
                output_json = output_dir / f"{pdb_name}.shifts.json"
                with open(output_json, 'w') as f:
                    json.dump({str(k): v for k, v in predictions.items()}, f, indent=2)
            
            output_seq = output_dir / f"{pdb_name}.seq"
            with open(output_seq, 'w') as f:
                f.write(f"{sequence}\n{structure}\n")
            
            success += 1
            total_preds += len(predictions)
            
        except Exception as e:
            print(f"  错误: {e}")
    
    print("\n" + "="*80)
    print(f"完成: {success} 个文件, {total_preds} 个预测")
    print("="*80)

if __name__ == "__main__":
    main()

