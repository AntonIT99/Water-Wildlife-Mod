package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Barrel jellyfish, Lungenqualle, rhizostome. Large, firm and nearly harmless. */
public class BarrelJellyfish extends WildJellyfish
{
    public BarrelJellyfish(EntityType<? extends BarrelJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BARREL_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.barrel_jellyfish.";
    }
}
