import requests, pathlib, json
from PIL import Image
from io import BytesIO
out=pathlib.Path('site/photos');out.mkdir(parents=True,exist_ok=True)
queries={'giraffe':'giraffe animal photograph','zebra':'plains zebra photograph','plane':'airplane in flight photograph','fruit':'apples fruit photograph','bird0':'Alcedo atthis France photograph','bird1':'Alcedo atthis Japan photograph','bird2':'Alcedo atthis India photograph'}
session=requests.Session();session.headers['User-Agent']='AI-Learning-Lab educational site (github.com/hereariim/AI-Learning-Lab)'
credits={}
for key,q in queries.items():
    try:
        data=session.get('https://commons.wikimedia.org/w/api.php',params={'action':'query','generator':'search','gsrsearch':q+' filetype:bitmap','gsrnamespace':6,'gsrlimit':15,'prop':'imageinfo','iiprop':'url|extmetadata','iiurlwidth':640,'format':'json'},timeout=30).json()
        for p in sorted(data.get('query',{}).get('pages',{}).values(),key=lambda p:p.get('index',999)):
            try:
                info=p['imageinfo'][0];meta=info['extmetadata'];lic=meta.get('LicenseShortName',{}).get('value','')
                if not any(t in lic for t in ['CC BY','CC0','Public domain']):continue
                response=session.get(info.get('thumburl',info['url']),timeout=30);response.raise_for_status()
                im=Image.open(BytesIO(response.content)).convert('RGB');im.thumbnail((640,480));im.save(out/(key+'.jpg'))
                credits[key]={'title':p['title'],'url':info['descriptionurl'],'license':lic,'artist':meta.get('Artist',{}).get('value','')}
                break
            except Exception:continue
    except Exception as e:print(key,e)
(out/'credits.json').write_text(json.dumps(credits))
