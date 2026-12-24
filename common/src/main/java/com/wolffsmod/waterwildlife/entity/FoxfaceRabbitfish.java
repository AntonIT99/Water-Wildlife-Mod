package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Foxface rabbitfish, Fuchsgesicht, poisson-lapin à tête de renard. Yellow with a black and white striped face. */
public class FoxfaceRabbitfish extends WildFish
{
    public FoxfaceRabbitfish(EntityType<? extends FoxfaceRabbitfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FOXFACE_RABBITFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.foxface_rabbitfish.";
    }
}
