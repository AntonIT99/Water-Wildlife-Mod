package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Three-spined stickleback, Dreistachliger Stichling, épinoche. Males build a nest and guard it. */
public class ThreeSpinedStickleback extends WildFish
{
    public ThreeSpinedStickleback(EntityType<? extends ThreeSpinedStickleback> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.THREE_SPINED_STICKLEBACK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.three_spined_stickleback.";
    }
}
