"""
通过文件阅读parquet文件
"""
import argparse
import pyarrow.parquet as pq
from tabulate import tabulate


def read_parquet_file(file_path, rows=5, columns=None, info=False, schema=False):
    """
    读取Parquet文件并返回指定内容

    参数:
        file_path: Parquet文件路径
        rows: 要显示的行数(0表示全部)
        columns: 要显示的列(逗号分隔或列表)
        info: 是否显示文件信息
        schema: 是否显示schema信息

    返回:
        根据参数返回不同的输出
    """
    try:
        # 读取Parquet文件
        table = pq.read_table(file_path)
        df = table.to_pandas()

        # 处理列选择
        if columns:
            if isinstance(columns, str):
                columns = [col.strip() for col in columns.split(',')]
            df = df[columns]

        # 处理行数限制
        display_rows = df if rows == 0 else df.head(rows)

        # 根据参数返回不同输出
        if info:
            return get_file_info(file_path, df, table)
        elif schema:
            return get_schema_info(table.schema)
        else:
            return tabulate(display_rows, headers='keys', tablefmt='psql', showindex=False)

    except Exception as e:
        return f"读取Parquet文件时出错: {str(e)}"


def get_file_info(file_path, df, table):
    """返回Parquet文件的基本信息"""
    info = {
        "文件路径": file_path,
        "行数": len(df),
        "列数": len(df.columns),
        "列名": ", ".join(df.columns),
        "文件大小(MB)": round(table.nbytes / (1024 * 1024), 2),
        "数据类型": {col: str(dtype) for col, dtype in df.dtypes.items()}
    }

    info_str = "\n".join([f"{k}: {v}" for k, v in info.items() if k != "数据类型"])
    info_str += "\n数据类型:\n" + "\n".join([f"  {col}: {dtype}" for col, dtype in info["数据类型"].items()])

    return info_str


def get_schema_info(schema):
    """返回Parquet文件的schema信息"""
    schema_info = []
    for field in schema:
        schema_info.append({
            "列名": field.name,
            "类型": str(field.type),
            "可为空": field.nullable,
            "元数据": dict(field.metadata) if field.metadata else None
        })

    return tabulate(schema_info, headers="keys", tablefmt="psql")


def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='Parquet文件阅读工具')
    parser.add_argument('file', help='Parquet文件路径')
    parser.add_argument('-r', '--rows', type=int, default=5,
                        help='显示的行数(默认:5, 0表示全部)')
    parser.add_argument('-c', '--columns', type=str,
                        help='要显示的列(逗号分隔)')
    parser.add_argument('-i', '--info', action='store_true',
                        help='显示文件信息')
    parser.add_argument('-s', '--schema', action='store_true',
                        help='显示schema信息')

    args = parser.parse_args()

    # 读取并显示结果
    result = read_parquet_file(
        args.file,
        rows=args.rows,
        columns=args.columns,
        info=args.info,
        schema=args.schema
    )

    print(result)


if __name__ == '__main__':
    main()
