package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black ghost knifefish, Weißstirn-Messerfisch, poisson-couteau fantôme. Feels its way with weak electricity. */
public class BlackGhostKnifefish extends WildFish
{
    public BlackGhostKnifefish(EntityType<? extends BlackGhostKnifefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_GHOST_KNIFEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_ghost_knifefish.";
    }
}
