package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sirajo Goby, Sirajo-Grundel, Gobie sirajo. */
public class SirajoGoby extends WildFish
{
    public SirajoGoby(EntityType<? extends SirajoGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SIRAJO_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sirajo_goby.";
    }
}
