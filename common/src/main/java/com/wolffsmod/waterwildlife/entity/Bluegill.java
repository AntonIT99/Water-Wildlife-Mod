package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluegill, Blauer Sonnenbarsch, crapet arlequin. The commonest sunfish of North American lakes. */
public class Bluegill extends WildFish
{
    public Bluegill(EntityType<? extends Bluegill> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUEGILL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluegill.";
    }
}
