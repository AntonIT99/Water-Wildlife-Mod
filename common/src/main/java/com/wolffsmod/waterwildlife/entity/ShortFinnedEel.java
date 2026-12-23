package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Short-finned eel, Australischer Kurzflossenaal, anguille à nageoires courtes. Leaves its pond after many years to spawn at sea. */
public class ShortFinnedEel extends WildFish
{
    public ShortFinnedEel(EntityType<? extends ShortFinnedEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHORT_FINNED_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.short_finned_eel.";
    }
}
