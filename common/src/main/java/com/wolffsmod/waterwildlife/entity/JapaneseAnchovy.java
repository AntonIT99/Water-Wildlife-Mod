package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Japanese anchovy, Japanische Sardelle, anchois japonais. Food of nearly everything that hunts off Japan. */
public class JapaneseAnchovy extends WildFish
{
    public JapaneseAnchovy(EntityType<? extends JapaneseAnchovy> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JAPANESE_ANCHOVY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.japanese_anchovy.";
    }
}
