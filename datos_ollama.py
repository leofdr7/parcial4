import ollama as kant #como el nombre de mi chucho
import json #para la estructura de respuestas del modelo, en este caso gemma3:1b
import tkinter as tk

historial=[]

esquema={
    'type':'object',
    'properties':{
        'respuesta':{'type':'string'},
        'puntos':{'type':'array','items':{'type':'string'}}
    },
    'required':['respuesta','puntos']
}

def preguntar(texto_usuario):
    historial.append({'role':'user','content':texto_usuario})
    respuesta=kant.chat(model='gemma3:1b', messages=historial, format=esquema)
    respuesta_usuario=respuesta['message']['content']
    historial.append({'role':'assistant','content':respuesta_usuario})
    return respuesta_usuario

def enviar():
    entrada_usuario=entrada.get()
    entrada.delete(0,tk.END)
    pantalla.insert(tk.END,'Tu: '+entrada_usuario+'\n')
    ventana.update()
    chatbot=preguntar(entrada_usuario)
    datos=json.loads(chatbot)
    pantalla.insert(tk.END,'Bot: '+datos['respuesta']+'\n')
    for punto in datos['puntos']:
        pantalla.insert(tk.END,'  - '+punto+'\n')
    pantalla.insert(tk.END,'\n')
    pantalla.see(tk.END)

ventana=tk.Tk()
ventana.title('Chatbot')

pantalla=tk.Text(ventana,width=60,height=20)
pantalla.pack()

entrada=tk.Entry(ventana,width=60)
entrada.pack()

boton=tk.Button(ventana,text='Enviar',command=enviar)
boton.pack()

ventana.mainloop()