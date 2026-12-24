package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Angelshark, Meerengel, ange de mer commun. A shark as flat as a ray that waits below the sand. */
public class Angelshark extends WildFish
{
    public Angelshark(EntityType<? extends Angelshark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANGELSHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.angelshark.";
    }
}
