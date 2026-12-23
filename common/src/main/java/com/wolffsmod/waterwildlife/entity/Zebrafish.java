package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Zebrafish, Zebrabärbling, poisson-zèbre. Tiny shoaling fish of pools, ditches and rice fields. */
public class Zebrafish extends WildFish
{
    public Zebrafish(EntityType<? extends Zebrafish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ZEBRAFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.zebrafish.";
    }
}
