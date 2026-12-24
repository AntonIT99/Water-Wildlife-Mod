package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant moray, Riesenmuräne, murène javanaise. The heaviest moray, brown with leopard spots. */
public class GiantMoray extends WildFish
{
    public GiantMoray(EntityType<? extends GiantMoray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_MORAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_moray.";
    }
}
