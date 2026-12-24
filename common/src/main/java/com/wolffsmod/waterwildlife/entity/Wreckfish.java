package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Wreckfish, Wrackbarsch, cernier commun. A massive bass of caves and wrecks in the deep. */
public class Wreckfish extends WildFish
{
    public Wreckfish(EntityType<? extends Wreckfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WRECKFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.wreckfish.";
    }
}
