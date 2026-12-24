package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Whiting, Wittling, merlan. Slim silver cod with a dark spot at the pectoral fin. */
public class Whiting extends WildFish
{
    public Whiting(EntityType<? extends Whiting> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.whiting.";
    }
}
