package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Opah, Gotteslachs, opah. The only fish known to be warm-blooded throughout. */
public class Opah extends WildFish
{
    public Opah(EntityType<? extends Opah> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OPAH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.opah.";
    }
}
