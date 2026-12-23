package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Compass jellyfish, Kompassqualle, méduse boussole. Its tentacles leave weals. */
public class CompassJellyfish extends WildJellyfish
{
    public CompassJellyfish(EntityType<? extends CompassJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMPASS_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.compass_jellyfish.";
    }
}
