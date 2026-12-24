package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pejerrey, Argentinischer Ährenfisch, pejerrey d'Argentine. Silver shoals of the lakes of the pampas. */
public class Pejerrey extends WildFish
{
    public Pejerrey(EntityType<? extends Pejerrey> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PEJERREY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pejerrey.";
    }
}
