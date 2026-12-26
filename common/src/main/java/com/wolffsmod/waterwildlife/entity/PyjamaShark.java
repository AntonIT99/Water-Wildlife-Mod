package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pyjama Shark, Pyjamahai, Requin pyjama. */
public class PyjamaShark extends WildFish
{
    public PyjamaShark(EntityType<? extends PyjamaShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PYJAMA_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pyjama_shark.";
    }
}
