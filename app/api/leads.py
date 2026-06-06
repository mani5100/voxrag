from fastapi import HTTPException
from app.models.schemas import LeadRequest
from app.core.config import supabase, SUPABASE_DB_URI
import traceback
from datetime import datetime
import psycopg2
from psycopg2.extras import RealDictCursor


async def save_lead(request: LeadRequest):
    """Save lead information (name and email) to database"""
    try:
        # Use direct database connection to bypass PostgREST schema cache
        conn = psycopg2.connect(SUPABASE_DB_URI)
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        query = """
            INSERT INTO leads (name, email, created_at)
            VALUES (%s, %s, NOW())
            ON CONFLICT (email) DO UPDATE 
            SET name = EXCLUDED.name, created_at = NOW()
            RETURNING id, name, email;
        """
        
        cursor.execute(query, (request.name, request.email))
        result = cursor.fetchone()
        conn.commit()
        
        cursor.close()
        conn.close()
        
        return {
            "success": True,
            "message": f"Lead saved successfully for {request.name}",
            "lead_id": result["id"] if result else None
        }
        
    except Exception as e:
        print(f"Error saving lead: {str(e)}")
        traceback.print_exc()
        return {
            "success": False,
            "message": "Failed to save lead information",
            "error": str(e)
        }
