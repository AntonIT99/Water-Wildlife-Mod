package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sucker head, Himalaya-Saugbarbe, garra de l'Himalaya. Holds on to stones with a disc under its mouth. */
public class SuckerHead extends WildFish
{
    public SuckerHead(EntityType<? extends SuckerHead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SUCKER_HEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sucker_head.";
    }
}
