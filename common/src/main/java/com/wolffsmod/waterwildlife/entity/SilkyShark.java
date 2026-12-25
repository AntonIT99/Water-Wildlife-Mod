package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silky shark, Seidenhai, requin soyeux. One of the most common sharks of the open ocean. */
public class SilkyShark extends WildFish
{
    public SilkyShark(EntityType<? extends SilkyShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILKY_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silky_shark.";
    }
}
