package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Nomura's jellyfish, Nomura-Qualle, méduse de Nomura. Bursts fishing nets by its weight. */
public class NomurasJellyfish extends WildJellyfish
{
    public NomurasJellyfish(EntityType<? extends NomurasJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NOMURAS_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.nomuras_jellyfish.";
    }
}
